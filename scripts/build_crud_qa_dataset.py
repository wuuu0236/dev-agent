#!/usr/bin/env python
"""构建「四件套齐全」的 RAG 评测数据集 —— 语料 / 问题 / 标准答案 / 出处标注

为什么需要这个脚本
------------------
项目原有的评测数据是**分裂的两半**，两边互不相通：

  · tests/golden_set.json        26 题，有 expected_sources（出处），但没有标准答案
  · pages/4_评估面板.py          15 题，有 reference（标准答案），但没有出处

  后果：有出处的只能算检索层（Recall@K / CP / CR），有答案的只能算生成层
  （Faithfulness / Answer Relevancy）。没有任何一道题能同时喂给两层。
  而检索层要算 Recall 必须有出处，生成层要算忠实度必须有参考答案，
  这是两个硬约束，缺一边就永远只能测半条链路。

数据从哪来
----------
  data/corpus/crud_rag/data/crud_split/split_merged.json（已在本地下好，238MB）

  CRUD-RAG（IAAR-Shanghai/CRUD_RAG，arXiv 2401.17043，ACM TOIS 收录）的
  QA 子集天然就是四件套：

    news1 / news2 / news3   → 语料（也即出处，可精确回溯到某一篇）
    questions               → 问题
    answers                 → 标准答案
    ID + 序号               → 出处标注

  三个任务天然分难度：1doc 是单文档事实题，2docs / 3docs 是需要跨篇
  比较推理的多跳题（官方用 Chain-of-Thought 分五步构造，不是简单拼接）。

产出结构
--------
  data/eval_sets/crud_qa/
    ├── corpus/                     语料，一篇新闻一个 .txt
    │   └── doc_<md5前12位>.txt     文件名用内容哈希，天然去重
    ├── questions.json              题库：问题 + 标准答案 + 出处 + 难度
    └── manifest.json               构建清单：数量统计与来源指纹

  gold_doc_ids 指向 corpus/ 下的文件名（不含扩展名），评测时把检索结果的
  source 归一化到同一形式即可比对。

为什么语料要按内容哈希去重
--------------------------
  同一篇新闻会在多个问答组里反复出现（一篇报道可以支撑好几个问题）。
  若按「组 ID + 序号」命名，同一段文本会存成多个文件，入库后变成多个
  重复切片，既浪费向量空间，又会让 BM25 的文档频率失真。按内容哈希命名
  后，一篇新闻只存一份，多个问题共享同一个 gold_doc_id。

用法
----
    python scripts/build_crud_qa_dataset.py --dry-run      # 只看统计，不写文件
    python scripts/build_crud_qa_dataset.py                # 全量构建
    python scripts/build_crud_qa_dataset.py --limit 50     # 只取前 50 题（快速验证）

  构建完成后可以在评估面板里新建知识库，把 corpus/ 整个目录导进去，
  再用 questions.json 跑评测。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
SOURCE = PROJECT_ROOT / "data" / "corpus" / "crud_rag" / "data" / "crud_split" / "split_merged.json"
OUT_DIR = PROJECT_ROOT / "data" / "eval_sets" / "crud_qa"
CORPUS_DIR = OUT_DIR / "corpus"

# 三个 QA 任务 → (跳数, 类型, 难度)
# 依据：1doc 问单篇里的具体细节（地点、人物、数字），2/3docs 是比较与推理题。
TASKS = {
    "questanswer_1doc":   (1, "fact",      "easy"),
    "questanswer_2docs":  (2, "reasoning", "medium"),
    "questanswer_3docs":  (3, "reasoning", "hard"),
}

# 文档字段的固定顺序：news1..news3
NEWS_KEYS = ("news1", "news2", "news3")

_WS = re.compile(r"[ \t\u3000]+")


def normalize_text(text: str) -> str:
    """压掉多余空白与行尾空格。

    只做无损规整，不改写内容——评测语料一旦被"美化"，出处分段就会和原文
    偏移，后续人工核对答案时对不上。
    """
    if not text:
        return ""
    lines = [_WS.sub(" ", ln).strip() for ln in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)


def doc_id_of(text: str) -> str:
    """按内容哈希生成稳定文件名。同一段文本永远得到同一个 id。"""
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    return f"doc_{h}"


def load_source() -> dict:
    if not SOURCE.exists():
        sys.exit(
            f"找不到语料文件：{SOURCE}\n"
            "先跑 python scripts/fetch_crud_rag.py --what eval 下载评测集。"
        )
    with open(SOURCE, encoding="utf-8") as f:
        return json.load(f)


def build(data: dict, limit: int | None) -> tuple[dict, dict, list]:
    """返回 (语料表, 统计, 题库)。

    语料表 doc_id -> {"text", "chars", "groups"}；groups 记录它被哪些问答组引用，
    便于日后反查"这篇新闻为什么在库里"。
    """
    corpus: dict[str, dict] = {}
    cases: list[dict] = []
    stats = {"skipped_empty": 0, "duplicate_docs": 0, "by_task": {}}

    for task, (hop, ctype, difficulty) in TASKS.items():
        items = data.get(task) or []
        kept = 0
        for group in items:
            if limit is not None and len(cases) >= limit:
                break

            question = normalize_text(group.get("questions") or "")
            answer = normalize_text(group.get("answers") or "")
            # 空题或空答案直接丢：缺了答案就算不了忠实度，留着只会让均值失真
            if not question or not answer:
                stats["skipped_empty"] += 1
                continue

            gold_ids: list[str] = []
            for key in NEWS_KEYS:
                text = normalize_text(group.get(key) or "")
                if not text:
                    continue
                did = doc_id_of(text)
                if did in corpus:
                    stats["duplicate_docs"] += 1
                    if did not in corpus[did]["groups"]:
                        corpus[did]["groups"].append(group.get("ID"))
                else:
                    corpus[did] = {
                        "text": text,
                        "chars": len(text),
                        "groups": [group.get("ID")],
                    }
                if did not in gold_ids:
                    gold_ids.append(did)

            if not gold_ids:
                stats["skipped_empty"] += 1
                continue

            # CRUD-RAG 的 ID 是**事件 ID**，不是题目 ID：同一个事件会在
            # 1doc / 2docs / 3docs 三个任务里各出一次题，题目、答案、语料都不同
            # （实测 800 个唯一 ID，其中 794 个三档都出现）。所以 ID 单独用
            # 无法唯一定位一条原始记录，必须拼上任务名才可回溯。
            cases.append(
                {
                    "id": f"q{len(cases) + 1:04d}",
                    "question": question,
                    "reference": answer,
                    "gold_doc_ids": gold_ids,
                    "hop": hop,
                    "task": task,
                    "type": ctype,
                    "difficulty": difficulty,
                    "topic": normalize_text(group.get("event") or "")[:120],
                    "event_id": group.get("ID"),
                    "source_ref": f"{task}:{group.get('ID')}",
                }
            )
            kept += 1
        stats["by_task"][task] = kept

    return corpus, stats, cases


def write_out(corpus: dict, cases: list, stats: dict) -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    for did, rec in corpus.items():
        (CORPUS_DIR / f"{did}.txt").write_text(rec["text"], encoding="utf-8")

    events = {c["event_id"] for c in cases}
    payload = {
        "meta": {
            "name": "CRUD-RAG 中文问答评测集（四件套）",
            "version": "1.1",
            "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "source_repo": "IAAR-Shanghai/CRUD_RAG",
            "source_file": "data/crud_split/split_merged.json",
            "source_paper": "CRUD-RAG, arXiv:2401.17043（ACM TOIS）",
            "corpus_docs": len(corpus),
            "total_questions": len(cases),
            "unique_events": len(events),
            "by_task": stats["by_task"],
            "dedup_removed": stats["duplicate_docs"],
            "note": (
                "gold_doc_ids 指向 corpus/ 下的文件名（不含扩展名）。"
                "评测时把检索结果的 source 归一化为该形式即可比对。"
                "题目与答案由原数据集的 ChatGPT/CoT 流程生成，非人工标注。"
                "注意：source_ref = 任务名:事件ID，才是唯一的原始记录坐标；"
                "event_id 单独不唯一（同一事件在三档难度各出一道题）。"
            ),
        },
        "corpus": [
            {
                "doc_id": did,
                "path": f"corpus/{did}.txt",
                "chars": rec["chars"],
                "source_groups": rec["groups"],
            }
            for did, rec in sorted(corpus.items())
        ],
        "cases": cases,
    }
    (OUT_DIR / "questions.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    manifest = {
        "built_at": payload["meta"]["built_at"],
        "source_size": SOURCE.stat().st_size if SOURCE.exists() else 0,
        "stats": stats,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="构建 CRUD-RAG 四件套评测集")
    ap.add_argument("--dry-run", action="store_true", help="只打印统计，不写文件")
    ap.add_argument("--limit", type=int, default=None, help="只取前 N 题（快速验证）")
    args = ap.parse_args()

    data = load_source()
    corpus, stats, cases = build(data, args.limit)

    total_chars = sum(rec["chars"] for rec in corpus.values())
    print(f"语料文档   {len(corpus)} 篇  {total_chars:,} 字  "
          f"(平均 {total_chars // max(len(corpus), 1)} 字/篇)")
    print(f"题目       {len(cases)} 条")
    for task, n in stats["by_task"].items():
        hop = TASKS[task][0]
        print(f"  · {task:20} hop={hop}  {n} 条")
    print(f"去重合并   {stats['duplicate_docs']} 次重复引用")
    print(f"丢弃空项   {stats['skipped_empty']} 条（缺问题或缺答案）")
    print(f"估算切片   ≈ {total_chars // 450} 个（按 500 字/块、50 重叠粗算）")

    # 完整性自检：每道题必须有答案 + 至少一个出处
    bad = [c for c in cases if not c["reference"] or not c["gold_doc_ids"]]
    print(f"完整性自检 {'通过' if not bad else f'失败 {len(bad)} 条'}")

    if args.dry_run:
        print("\n[dry-run] 未写文件。")
        return

    write_out(corpus, cases, stats)
    print(f"\n已写入 {OUT_DIR}")
    print(f"  · corpus/          {len(corpus)} 个 .txt")
    print(f"  · questions.json   {len(cases)} 条用例")


if __name__ == "__main__":
    main()
