"""
RAGAS 评估器 —— 用业界标准框架（ragas）跑四维指标，输出 0-100 百分制。

与手写版（src/evaluation.py）的关系：
  · 手写四维（Context Recall / Precision / Faithfulness / Answer Relevancy）
    就是 RAGAS 的核心四指标，这里用 RAGAS 标准化计算（且保留手写版做对照/教学）。
  · 手写版是 1-5 分，RAGAS 输出 0-1，统一 ×100 变百分制展示。

三个 DeepSeek / 硅基流动兼容坑（踩过，别回退）：
  1. DeepSeek API 只接受 n=1。ragas 内部 n>1 的多次生成是通过
     prompts=[prompt]*n 实现的——所以设 bypass_n=True + ChatOpenAI(n=1)，
     API 层永远 n=1，多次生成照常。
  2. OpenAIEmbeddings 默认 check_embedding_ctx_length=True 会把文本先
     tiktoken 成 token 数组再请求，硅基流动 /embeddings 不接受整数数组，
     必须设 False 让 langchain 直接发字符串。
  3. ragas 默认 RunConfig 是 timeout=180 / max_retries=10 / max_workers=16，
     这套默认在 DeepSeek 上会成片超时（Context Precision 每题要调 10 次 LLM，
     30 题就有 16 题算不出分）。必须显式传 RunConfig，并对缺指标的题做补算，
     见 _run_config 和 RAGAS_* 常量。

对外 API：
  run_ragas_eval(kb_id, test_questions, top_k=5) -> dict
      {metrics: {name: 0-100 均值, ...},
       scored_cases: {name: 算出来的题数}, failed_cases: {name: 没算出来的题数},
       retry: {rounds_used, first_round_missing, recovered},
       details: [{question, answer, scores: {name: 0-100 或 None}, failed_metrics: [...]}]}
      scores 里 None 表示「这题没算出分」（超时 / 判分解析失败），与 0 分不同。
  compare_configs(kb_id, test_questions, configs) -> dict
      同一测试集多组配置各跑一遍，用于对比评分（如 top_k 调优）。
"""
import os
import json
import glob
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.run_config import RunConfig
from ragas.llms import _LangchainLLMWrapper
from ragas.embeddings import _LangchainEmbeddingsWrapper
from ragas.metrics import context_precision, context_recall, faithfulness, answer_relevancy

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from src.config import EMBEDDING_API_KEY, EMBEDDING_API_BASE, EMBEDDING_MODEL, DATA_DIR
from src.rag_qa import rag_query

load_dotenv()

EVAL_HISTORY_DIR = DATA_DIR / "eval_history"

# RAGAS 判分时的超时 / 并发 / 补算（都可用环境变量覆盖）
#
#   RAGAS_TIMEOUT       单次 LLM 调用最长等待秒数。ragas 默认 180，在 DeepSeek 上偏短：
#                       Context Precision 要先让模型写理由、再下判决，单题 5 个 chunk
#                       就是 10 次调用，慢一点就撞线。
#   RAGAS_MAX_RETRIES   ragas 内部重试次数，默认 10 且带指数退避 —— 配大了只会把整体
#                       拖长，真正的兜底交给外层「补算轮」。压到 1，失败就交给补算。
#   RAGAS_MAX_WORKERS   并发数。ragas 默认 16 会把 DeepSeek 的限速打满，反而成片超时。
#   RAGAS_RETRY_ROUNDS  补算轮数（不含首轮）。首轮 30 题里 16 题超时，补算轮只剩 16 题，
#                       并发压力骤降，同一道题往往第二轮就出来了。
#
# 依据：2026-11-02 用默认配置跑 30 题，CP 只有 14/30 算出分（16 条 TimeoutError），
# 且同一道题两轮分数从 100 跳到「未计分」，说明缺的那一半是测量噪声而非题目差异。
RAGAS_TIMEOUT = int(os.getenv("RAGAS_TIMEOUT", "300"))
RAGAS_MAX_RETRIES = int(os.getenv("RAGAS_MAX_RETRIES", "1"))
RAGAS_MAX_WAIT = int(os.getenv("RAGAS_MAX_WAIT", "15"))
RAGAS_MAX_WORKERS = int(os.getenv("RAGAS_MAX_WORKERS", "8"))
RAGAS_RETRY_ROUNDS = int(os.getenv("RAGAS_RETRY_ROUNDS", "2"))

# 四指标 = 手写版的四维
METRICS = [context_precision, context_recall, faithfulness, answer_relevancy]
METRIC_NAMES = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]


def _make_llm():
    """ragas 的 LLM wrapper（DeepSeek，兼容 n=1 限制）。"""
    return _LangchainLLMWrapper(
        ChatOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
            temperature=0.1,
            n=1,          # DeepSeek 只支持 n=1
        ),
        bypass_n=True,    # 阻止 ragas 把 n 改成 >1
    )


def _make_embeddings():
    """ragas 的 Embedding wrapper（硅基流动，兼容 token 数组限制）。"""
    return _LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=EMBEDDING_API_KEY or LLM_API_KEY,
            base_url=EMBEDDING_API_BASE,
            check_embedding_ctx_length=False,  # 硅基流动不接受 token 数组 input
        )
    )


def _run_config() -> RunConfig:
    """ragas 的超时 / 并发 / 重试配置（默认值针对 DeepSeek 调过，见文件头常量）。

    seed 固定 42：抽样和判分里若用到随机性，同一份测试集重跑才可比。
    """
    return RunConfig(
        timeout=RAGAS_TIMEOUT,
        max_retries=RAGAS_MAX_RETRIES,
        max_wait=RAGAS_MAX_WAIT,
        max_workers=RAGAS_MAX_WORKERS,
        seed=42,
    )


def _to_percent(v) -> float:
    """0-1 → 0-100 百分制（容忍 None/nan）。"""
    try:
        if v is None or (isinstance(v, float) and v != v):  # nan
            return 0.0
        return round(float(v) * 100, 1)
    except (TypeError, ValueError):
        return 0.0


def _percent_or_none(v) -> float | None:
    """0-1 → 0-100 百分制；**没算出来就返回 None，不要变成 0.0**。

    这是「0 分」和「没算」的分界线。ragas 在单题失败（LLM 超时、判分结果解析不出来）
    时该指标给 NaN，而 `_to_percent` 会把 NaN 压成 0.0 —— 于是明细里「真的 0 分」
    和「根本没打上分」长得一模一样。

    2026-11-02 的 10 题试跑就踩到：CP 均值 69.5 是按 7 题算的，另外 3 题 TimeoutError，
    但明细里那 3 题显示 CP=0.0，看起来像「检索完全没命中」。

    均值侧用 `_mean_percent`（NaN 跳过、分母按有效题数），明细侧用这个函数保留 None。
    """
    f = _as_float(v)
    return None if f is None else round(f * 100, 1)


def _as_float(v):
    """取数值；None / NaN / 非数字一律返回 None（表示「这道题没算出来」）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _mean_percent(values) -> float:
    """把 0-1 分数列表求均值再转百分制，**忽略 NaN**。

    为什么不能写 `sum(col) / len(col)`：ragas 在单题失败（超时、判分解析失败）时
    该指标会给 NaN，而 `sum()` 一旦遇到 NaN 整个结果就是 NaN，`_to_percent` 再把
    NaN 变成 0 —— **一道题超时就能让整批均分归零**。

    2026-10-28 补跑时踩到过：逐题有 100 / 80.6 / 95 这样的高分，面板均分却显示 0.0。
    现在改为按有效题数求均值（分母是真正算出来的题数，不是总题数），
    调用方另附 `scored_cases` 说明每个指标用了几题。
    """
    valid = [f for f in (_as_float(v) for v in values) if f is not None]
    return _to_percent(sum(valid) / len(valid)) if valid else 0.0


def _preflight() -> str | None:
    """跑评估前的依赖检查：向量库不可达就别开始。返回失败提示，可用时返回 None。

    为什么必须前置：评估的第一步是逐题跑 rag_query，而检索依赖 Milvus（独立服务）。
    服务没起时每题都会失败、四维全记 0——面板上会显示一份"看起来跑完了、分数惨不忍睹"
    的存档，比直接报错更难判断原因。所以在这里拦住，给一句能照做的提示。

    口径与 web_api 的 _require_vector_store() 一致（都走 ensure_ready），
    区别只是评估有两种调用方（Streamlit 面板 / 命令行脚本），所以返回 error 字段
    而不是抛 HTTPException。
    """
    from src.vector_store import ensure_ready

    try:
        ready, detail = ensure_ready()
    except Exception as e:  # ensure_ready 自身不该抛，兜一层防它变成诡异 traceback
        return f"向量库检查失败：{type(e).__name__}: {e}"
    return None if ready else detail


def run_ragas_eval(kb_id: str, test_questions: list[dict], top_k: int = 5) -> dict:
    """
    对一份测试集跑 RAGAS 四指标。

    test_questions: [{"question": "...", "reference": "...", ...}, ...]
    返回：{metrics: 百分制均值, scored_cases, failed_cases, retry, details}
          details 里 scores 的 None 表示该题该指标没算出来（超时 / 判分解析失败）；
          缺指标的题会自动补算 RAGAS_RETRY_ROUNDS 轮，retry 里记录救回了多少。
    向量库不可达时返回 {"error": <可读提示>}，不会跑出一份全 0 的假结果。
    """
    if not test_questions:
        return {"error": "测试集为空"}

    problem = _preflight()
    if problem:
        return {"error": problem}

    samples = []
    details = []

    # 1. 对每题跑 RAG 管线（检索 + 生成），收集 answer 和 retrieved_contexts
    total = len(test_questions)
    for idx, item in enumerate(test_questions, 1):
        result = rag_query(kb_id, item["question"], top_k=top_k)
        contexts = [c["content"] for c in result.get("contexts", [])]
        samples.append(SingleTurnSample(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=contexts,
            reference=item["reference"],
        ))
        details.append({
            "question": item["question"],
            "answer": result["answer"],
        })
        print(f"  [生成] {idx}/{total}  {item['question'][:24]}", flush=True)

    # 2. RAGAS 打分（LLM judge + 语义相似度），缺指标的题分轮补算
    #
    # 为什么不是"evaluate 一次就完事"：Context Precision 对每个 chunk 要调两次 LLM
    # （先写理由、再下判决），5 个 chunk 就是 10 次调用/题。30 题挂在同一批并发上，
    # 撞到限速就成片 TimeoutError —— 2026-11-02 默认配置下 CP 只算出 14/30 题。
    #
    # 这里改成：先跑一轮 → 把仍缺指标的题拎出来单独再跑（最多 RAGAS_RETRY_ROUNDS 轮）。
    # 补算轮待办题数骤减（30 → 16 → 少量），并发压力随之下降，同一道题常常第二轮就出分。
    # 补算仍失败的保留 None，**绝不填 0**，否则就又回到"超时伪装成 0 分"的老问题。
    scores_by_case = [{name: None for name in METRIC_NAMES} for _ in samples]
    rounds_used = 0
    first_round_missing: dict[str, int] = {}

    for round_idx in range(RAGAS_RETRY_ROUNDS + 1):
        pending = [i for i, row in enumerate(scores_by_case)
                   if any(row[name] is None for name in METRIC_NAMES)]
        if not pending:
            break
        rounds_used = round_idx + 1
        if round_idx > 0:
            print(f"  [补算] 第 {round_idx} 轮：{len(pending)} 题仍缺指标，重跑", flush=True)
        res = evaluate(
            dataset=EvaluationDataset(samples=[samples[i] for i in pending]),
            metrics=list(METRICS),
            llm=_make_llm(),
            embeddings=_make_embeddings(),
            run_config=_run_config(),
            show_progress=True,
            raise_exceptions=False,  # 单题失败不拖垮整批，该题该指标记 NaN（明细里显示为未计分）
        )
        rows = res.to_pandas()
        for local_i, global_i in enumerate(pending):
            for name in METRIC_NAMES:
                v = _as_float(rows[name].iloc[local_i])
                if v is not None and scores_by_case[global_i][name] is None:
                    scores_by_case[global_i][name] = v
        # 首轮结束时缺多少：这是"没补算的话会长什么样"，留存下来才能说清补算救了几个
        if round_idx == 0:
            first_round_missing = {
                n: total - sum(1 for r in scores_by_case if r[n] is not None)
                for n in METRIC_NAMES
            }

    # 3. 逐题分数 + 均值（均值忽略 None，见 _mean_percent）
    metrics = {}
    scored_cases = {}
    for name in METRIC_NAMES:
        col = [row[name] for row in scores_by_case]
        valid = [v for v in col if v is not None]
        scored_cases[name] = len(valid)
        metrics[name] = _mean_percent(col)

    # 明细里保留 None：这题没算出分（超时 / 判分解析失败），不是 0 分。
    # failed_metrics 直接给出是哪几个指标缺了，调用方不必自己去判空。
    for i, detail in enumerate(details):
        detail["scores"] = {name: _percent_or_none(scores_by_case[i][name]) for name in METRIC_NAMES}
        detail["failed_metrics"] = [n for n in METRIC_NAMES if detail["scores"][n] is None]

    # scored_cases 一并返回：面板要能说出"这个 37.6 是基于 8/10 题算的"，
    # 否则读者会把「部分题没算出来」误当成「全部题都这么差」。
    failed_cases = {name: total - scored_cases[name] for name in METRIC_NAMES}
    recovered = {n: first_round_missing.get(n, 0) - failed_cases[n] for n in METRIC_NAMES}
    return {
        "metrics": metrics,
        "scored_cases": scored_cases,
        "failed_cases": failed_cases,
        # 补算账本：首轮缺多少 → 救回多少 → 最终仍缺多少。
        # 有它才能判断"这个均值靠不靠得住"：救不回的比例高，说明不是偶发超时。
        "retry": {
            "rounds_used": rounds_used,
            "max_rounds": RAGAS_RETRY_ROUNDS + 1,
            "first_round_missing": first_round_missing,
            "recovered": recovered,
        },
        "details": details,
    }


# ================================================================
# 对比 harness：同一测试集、多组配置各跑一遍（对比评分）
# ================================================================

def compare_configs(kb_id: str, test_questions: list[dict],
                    configs: list[dict], save: bool = True) -> dict:
    """
    同一测试集、多组检索配置各跑一遍 RAGAS，输出对比结果。

    configs: [{"name": "top_k=3", "top_k": 3}, {"name": "top_k=5", "top_k": 5}, ...]
    返回：{timestamp, kb_id, test_size, results: [{name, config, metrics, details}]}
    """
    if not configs:
        return {"error": "配置为空"}

    problem = _preflight()
    if problem:
        return {"error": problem}

    results = []
    for cfg in configs:
        top_k = cfg.get("top_k", 5)
        res = run_ragas_eval(kb_id, test_questions, top_k=top_k)
        if "error" in res:
            # 一组配置失败就整体中止，**不落存档**。否则历史里会多一份 metrics 全空的
            # 记录，面板上看起来像"跑完了但特别差"，实际是根本没跑成。
            return {"error": f"配置 {cfg.get('name', '?')} 评估失败：{res['error']}"}
        results.append({
            "name": cfg["name"],
            "config": cfg,
            "metrics": res.get("metrics", {}),
            # 每个指标实际算出几题：均值是"按有效题数"求的，存档要留下分母
            "scored_cases": res.get("scored_cases", {}),
            # 没算出来的题数（超时 / 判分解析失败）。和 scored_cases 互为补数，
            # 单列一份是为了让读存档的人不用自己拿 test_size 去减。
            "failed_cases": res.get("failed_cases", {}),
            # 补算账本（首轮缺多少、救回多少、跑了几轮）
            "retry": res.get("retry", {}),
            "details": res.get("details", []),
        })

    out = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "kb_id": kb_id,
        "test_size": len(test_questions),
        "results": results,
    }

    if save:
        save_result(out)
    return out


# ================================================================
# 结果持久化：每次对比存档，面板可回看历史
# ================================================================

def save_result(result: dict) -> str:
    """把一次对比结果存成 JSON，返回文件名。"""
    EVAL_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path = EVAL_HISTORY_DIR / fname
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return fname


def _safe_archive_path(filename: str):
    """把存档文件名解析成 EVAL_HISTORY_DIR 下的路径；任何越界写法返回 None。

    这个校验是补上的：`filename` 直接从 URL 参数来（/api/eval/history/{filename}），
    原先直接拼 `EVAL_HISTORY_DIR / filename`，等于允许 `../../.env` 这类写法读出
    目录外的文件。只接受纯文件名 + .json 后缀。
    """
    name = os.path.basename(filename or "")
    if not name or name != filename or not name.endswith(".json"):
        return None
    path = EVAL_HISTORY_DIR / name
    return path if path.exists() else None


def list_history(kb_id: str | None = None) -> list[dict]:
    """列出所有历史对比存档（倒序，最新在前）。传 kb_id 时只返回该知识库的。

    为什么要这个过滤：存档里记着 kb_id，但面板原先一律取"最新一份"——
    换个知识库看评估，显示的还是上一个库的数字。过滤放在这里，
    API 和 Streamlit 两个调用方都能用同一个口径。
    """
    files = sorted(glob.glob(str(EVAL_HISTORY_DIR / "eval_*.json")), reverse=True)
    out = []
    for f in files:
        try:
            data = json.loads(open(f, encoding="utf-8").read())
        except (json.JSONDecodeError, OSError):
            continue
        if kb_id and data.get("kb_id") != kb_id:
            continue
        out.append({
            "file": os.path.basename(f),
            "timestamp": data.get("timestamp", ""),
            "kb_id": data.get("kb_id", ""),
            "test_size": data.get("test_size", 0),
            "configs": [r["name"] for r in data.get("results", [])],
        })
    return out


def load_history(filename: str) -> dict | None:
    """加载一份历史对比结果。"""
    path = _safe_archive_path(filename)
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


# ================================================================
# 检索层评测存档（scripts/eval_retrieval.py 产出）—— 只读访问
#
# 与 RAGAS 是**两件事**，刻意分开存两类文件、用两个前缀：
#   · RAGAS（eval_*.json）        端到端：检索 + 生成，四维指标，需要 LLM 判分
#   · 检索层（retrieval_eval_*.json）只测召回：Recall@K / Hit@K / MRR，纯计算
# 之后那批检索优化（精排 A/B 的 Recall@5 0.960→1.000）留下的就是后者，
# 原先没有任何界面入口，数据躺在 data/eval_history/ 里只能翻文件。
# ================================================================

RETRIEVAL_ARCHIVE_PREFIX = "retrieval_eval_"


def list_retrieval_history(kb_id: str | None = None) -> list[dict]:
    """列出检索层评测存档（倒序）。传 kb_id 时只返回该知识库的。

    摘要只取面板要显示的那几个字段，details 留到详情接口再给（单份 26 题
    的 details 有几十 KB，列表里不需要）。
    `Recall@K` 这类键名里的 K 跟着存档自己的 top_k 走，不是写死的 5。
    """
    pattern = str(EVAL_HISTORY_DIR / f"{RETRIEVAL_ARCHIVE_PREFIX}*.json")
    files = sorted(glob.glob(pattern), reverse=True)
    out = []
    for f in files:
        try:
            data = json.loads(open(f, encoding="utf-8").read())
        except (json.JSONDecodeError, OSError):
            continue
        if kb_id and data.get("kb_id") != kb_id:
            continue
        summary = data.get("summary") or {}
        k = data.get("top_k") or 5
        out.append({
            "file": os.path.basename(f),
            "timestamp": data.get("timestamp", ""),
            "kb_id": data.get("kb_id", ""),
            "kb_name": data.get("kb_name", ""),
            "top_k": k,
            "rerank": data.get("rerank"),
            "bm25_weight": data.get("bm25_weight"),
            "vector_weight": data.get("vector_weight"),
            "cases_total": summary.get("cases_total", 0),
            "recall": summary.get(f"Recall@{k}"),
            "hit": summary.get(f"Hit@{k}"),
            "hit1": summary.get("Hit@1"),
            "mrr": summary.get("MRR"),
        })
    return out


def load_retrieval_history(filename: str) -> dict | None:
    """加载一份检索层评测存档（含逐题 details）。"""
    path = _safe_archive_path(filename)
    if path is None or not path.name.startswith(RETRIEVAL_ARCHIVE_PREFIX):
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
