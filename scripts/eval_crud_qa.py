#!/usr/bin/env python
"""CRUD-RAG 四件套的检索层评测 —— 算真 Recall@K / MRR

和 scripts/eval_retrieval.py 的区别
----------------------------------
  eval_retrieval.py 读 tests/golden_set.json，字段是 expected_sources（文件名）。
  本脚本读 data/eval_sets/crud_qa/questions.json，字段是 gold_doc_ids（无扩展名）。

  两者比对前都要归一化：检索结果的 source 是 `doc_xxx.txt`，gold 是 `doc_xxx`。
  统一用 Path(source).stem 取主干再比。**归一化方式必须和入库时一致**，
  否则会出现"明明检索到了却全判未命中"的假 0 分。

为什么额外按跳数分组
------------------
  1doc 是单文档事实题，2docs / 3docs 要跨篇比较推理。混在一起算平均，
  会把"多跳检索弱"这个结论藏起来。分组后能直接看出是哪一档拖后腿。

指标口径
--------
  Recall@K    命中的 gold 文档数 / 该题 gold 总数（多跳题可能不满 1.0）
  Hit@K       前 K 条里至少命中一个 gold 的比例（用户能不能看到线索）
  Hit@1       第一条就命中的比例
  MRR         第一个命中结果排名倒数
  Precision@K 前 K 条里 gold 的占比（检索噪声有多大）

只跑检索，不调 LLM —— 秒级到分钟级，可反复跑做 A/B。

用法
----
    python scripts/eval_crud_qa.py --kb <kb_id>                     # 全量 2394 题
    python scripts/eval_crud_qa.py --kb <kb_id> --limit 300         # 先跑 300 题
    python scripts/eval_crud_qa.py --kb <kb_id> --sample 300        # 随机抽 300 题
    python scripts/eval_crud_qa.py --kb <kb_id> --top-k 10          # 改召回深度
    python scripts/eval_crud_qa.py --kb <kb_id> --no-save           # 不写存档
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "eval_sets" / "crud_qa"
QUESTIONS = DATA_DIR / "questions.json"
HISTORY_DIR = PROJECT_ROOT / "data" / "eval_history"

ARCHIVE_PREFIX = "retrieval_eval_"


def stem(name: str) -> str:
    """把 source 归一化成 doc_id：doc_xxx.txt -> doc_xxx"""
    return Path(name or "").stem


def load_cases(limit: int | None, sample: int | None, hop: int | None) -> list[dict]:
    if not QUESTIONS.exists():
        sys.exit(f"找不到 {QUESTIONS}\n先跑 python scripts/build_crud_qa_dataset.py")
    with open(QUESTIONS, encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("cases") or []
    if hop:
        cases = [c for c in cases if c.get("hop") == hop]
    if sample:
        if sample < len(cases):
            # 固定种子：抽样可复现，否则两次跑的数字没法比
            cases = random.Random(42).sample(cases, sample)
    if limit:
        cases = cases[:limit]
    return cases


def evaluate(kb_id: str, cases: list[dict], top_k: int,
             rerank: bool | None) -> dict:
    from src.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(kb_id)
    details = []
    t0 = time.time()

    for idx, case in enumerate(cases, 1):
        q = case["question"]
        gold = {stem(g) for g in (case.get("gold_doc_ids") or [])}

        results = retriever.search(q, top_k=top_k, rerank=rerank)
        got = [stem(r.get("source", "")) for r in results]

        hits = [s for s in got if s in gold]
        recall = len(set(hits)) / len(gold) if gold else 0.0
        rr = 0.0
        for i, s in enumerate(got, start=1):
            if s in gold:
                rr = 1.0 / i
                break
        hit1 = 1.0 if (got and got[0] in gold) else 0.0
        prec = (len(set(hits)) / len(got)) if got else 0.0

        details.append({
            "id": case.get("id"),
            "question": q,
            "hop": case.get("hop"),
            "difficulty": case.get("difficulty"),
            "expected": sorted(gold),
            "got": got,
            "recall": recall,
            "mrr": rr,
            "hit@1": hit1,
            "precision": prec,
            "missed": sorted(gold - set(hits)),
        })

        if idx % 50 == 0 or idx == len(cases):
            el = time.time() - t0
            print(f"  [{idx}/{len(cases)}] {el:.0f}s  "
                  f"当前 Recall@{top_k}={sum(d['recall'] for d in details)/len(details):.3f}",
                  flush=True)

    def agg(rows: list[dict]) -> dict:
        n = len(rows)
        if not n:
            return {}
        return {
            "cases": n,
            f"Recall@{top_k}": round(sum(d["recall"] for d in rows) / n, 4),
            f"Hit@{top_k}": round(sum(1 for d in rows if d["recall"] > 0) / n, 4),
            "Hit@1": round(sum(d["hit@1"] for d in rows) / n, 4),
            "MRR": round(sum(d["mrr"] for d in rows) / n, 4),
            f"Precision@{top_k}": round(sum(d["precision"] for d in rows) / n, 4),
        }

    summary = agg(details)
    summary["cases_with_zero_recall"] = sum(1 for d in details if d["recall"] == 0)

    # 按跳数分组：多跳题是不是明显更差，一眼能看出来
    by_hop: dict[str, dict] = {}
    groups: dict[int, list[dict]] = defaultdict(list)
    for d in details:
        groups[d["hop"] or 0].append(d)
    for h in sorted(groups):
        by_hop[f"hop{h}"] = agg(groups[h])

    return {"summary": summary, "by_hop": by_hop,
            "elapsed_sec": round(time.time() - t0, 1), "details": details}


def print_report(result: dict, top_k: int, kb_id: str, kb_name: str,
                 rerank: bool | None) -> None:
    s, b = result["summary"], result["by_hop"]
    print()
    print("=" * 62)
    print(f"CRUD-RAG 检索层基线  |  {kb_name} ({kb_id})")
    print("=" * 62)
    print(f"  用例数              {s['cases']}")
    print(f"  Recall@{top_k}      {s[f'Recall@{top_k}']:.3f}   gold 文档被召回的比例")
    print(f"  Hit@{top_k}         {s[f'Hit@{top_k}']:.3f}   前 {top_k} 条至少命中一个")
    print(f"  Hit@1            {s['Hit@1']:.3f}   第一条就命中")
    print(f"  MRR              {s['MRR']:.3f}   首个命中的排名倒数")
    print(f"  Precision@{top_k}   {s[f'Precision@{top_k}']:.3f}   前 {top_k} 条里 gold 占比")
    print(f"  零召回题数          {s['cases_with_zero_recall']} / {s['cases']}")
    print(f"  耗时              {result['elapsed_sec']}s")
    print("-" * 62)
    print("  按跳数分组：")
    for k, v in b.items():
        print(f"    {k:6} n={v['cases']:4}  Recall@{top_k}={v[f'Recall@{top_k}']:.3f}  "
              f"Hit@1={v['Hit@1']:.3f}  MRR={v['MRR']:.3f}")
    print("=" * 62)

    zero = [d for d in result["details"] if d["recall"] == 0]
    if zero:
        print(f"\n零召回 {len(zero)} 条（优先排查：分块 / 分词 / 检索深度）：")
        for d in zero[:8]:
            print(f"  · [{d['id']}] {d['question'][:40]}")
            print(f"    期望 {d['expected'][:2]} → 实得 {d['got'][:3]}")
    print()


def save_archive(result: dict, kb_id: str, kb_name: str, top_k: int,
                 rerank: bool | None) -> Path:
    from src.config import BM25_WEIGHT, VECTOR_WEIGHT

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    payload = {
        "timestamp": ts.isoformat(timespec="seconds"),
        "kb_id": kb_id,
        "kb_name": kb_name,
        "top_k": top_k,
        "rerank": rerank,
        "bm25_weight": BM25_WEIGHT,
        "vector_weight": VECTOR_WEIGHT,
        "golden_set": "data/eval_sets/crud_qa/questions.json",
        "dataset": "crud_qa",
        "summary": result["summary"],
        "by_hop": result["by_hop"],
        "details": result["details"],
    }
    path = HISTORY_DIR / f"{ARCHIVE_PREFIX}{ts.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="CRUD-RAG 检索层评测")
    ap.add_argument("--kb", required=True, help="知识库 ID")
    ap.add_argument("--top-k", type=int, default=5, help="召回深度")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题")
    ap.add_argument("--sample", type=int, default=None, help="随机抽 N 题（种子固定）")
    ap.add_argument("--hop", type=int, choices=[1, 2, 3], default=None, help="只跑某一跳数")
    ap.add_argument("--rerank", dest="rerank", action="store_true", default=None,
                    help="强制开精排")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false",
                    help="强制关精排（做 A/B）")
    ap.add_argument("--no-save", action="store_true", help="不写存档")
    args = ap.parse_args()

    from src.database import get_kb
    from src.vector_store import ensure_ready

    kb = get_kb(args.kb)
    if not kb:
        sys.exit(f"知识库不存在: {args.kb}")
    ready, detail = ensure_ready()
    if not ready:
        sys.exit(f"向量库不可用：{detail}")

    cases = load_cases(args.limit, args.sample, args.hop)
    if not cases:
        sys.exit("没有可用用例")
    print(f"用例 {len(cases)} 条，top_k={args.top_k}")

    result = evaluate(args.kb, cases, args.top_k, args.rerank)
    print_report(result, args.top_k, args.kb, kb.get("name", ""), args.rerank)

    if not args.no_save:
        p = save_archive(result, args.kb, kb.get("name", ""), args.top_k, args.rerank)
        print(f"存档：{p}")


if __name__ == "__main__":
    main()
