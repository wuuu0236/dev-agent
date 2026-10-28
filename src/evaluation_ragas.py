"""
RAGAS 评估器 —— 用业界标准框架（ragas）跑四维指标，输出 0-100 百分制。

与手写版（src/evaluation.py）的关系：
  · 手写四维（Context Recall / Precision / Faithfulness / Answer Relevancy）
    就是 RAGAS 的核心四指标，这里用 RAGAS 标准化计算（且保留手写版做对照/教学）。
  · 手写版是 1-5 分，RAGAS 输出 0-1，统一 ×100 变百分制展示。

两个 DeepSeek / 硅基流动兼容坑（踩过，别回退）：
  1. DeepSeek API 只接受 n=1。ragas 内部 n>1 的多次生成是通过
     prompts=[prompt]*n 实现的——所以设 bypass_n=True + ChatOpenAI(n=1)，
     API 层永远 n=1，多次生成照常。
  2. OpenAIEmbeddings 默认 check_embedding_ctx_length=True 会把文本先
     tiktoken 成 token 数组再请求，硅基流动 /embeddings 不接受整数数组，
     必须设 False 让 langchain 直接发字符串。

对外 API：
  run_ragas_eval(kb_id, test_questions, top_k=5) -> dict
      {metrics: {name: 0-100 均值, ...}, details: [{question, answer, scores: {...}}]}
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
from ragas.llms import _LangchainLLMWrapper
from ragas.embeddings import _LangchainEmbeddingsWrapper
from ragas.metrics import context_precision, context_recall, faithfulness, answer_relevancy

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from src.config import EMBEDDING_API_KEY, EMBEDDING_API_BASE, EMBEDDING_MODEL, DATA_DIR
from src.rag_qa import rag_query

load_dotenv()

EVAL_HISTORY_DIR = DATA_DIR / "eval_history"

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


def _to_percent(v) -> float:
    """0-1 → 0-100 百分制（容忍 None/nan）。"""
    try:
        if v is None or (isinstance(v, float) and v != v):  # nan
            return 0.0
        return round(float(v) * 100, 1)
    except (TypeError, ValueError):
        return 0.0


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
    返回：{metrics: {name: 百分制均值}, details: [{question, answer, scores}]}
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

    # 2. RAGAS 打分（LLM judge + 语义相似度）
    dataset = EvaluationDataset(samples=samples)
    result = evaluate(
        dataset=dataset,
        metrics=list(METRICS),
        llm=_make_llm(),
        embeddings=_make_embeddings(),
        show_progress=True,
        raise_exceptions=False,  # 单题失败不拖垮整批，分数记 0
    )

    # 3. 逐题分数 + 均值（均值忽略 NaN，见 _mean_percent）
    rows = result.to_pandas()
    metrics = {}
    scored_cases = {}
    for name in METRIC_NAMES:
        col = rows[name].tolist()
        valid = [v for v in (_as_float(x) for x in col) if v is not None]
        scored_cases[name] = len(valid)
        metrics[name] = _mean_percent(col)

    for i, detail in enumerate(details):
        detail["scores"] = {name: _to_percent(rows[name].iloc[i]) for name in METRIC_NAMES}

    # scored_cases 一并返回：面板要能说出"这个 37.6 是基于 8/10 题算的"，
    # 否则读者会把「部分题没算出来」误当成「全部题都这么差」。
    return {"metrics": metrics, "scored_cases": scored_cases, "details": details}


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
