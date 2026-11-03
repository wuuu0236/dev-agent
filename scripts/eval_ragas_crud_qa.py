#!/usr/bin/env python
"""在 CRUD-RAG 四件套上跑 RAGAS 生成层评测（CP / CR / FA / AR）

和检索层评测的分工
------------------
  scripts/eval_crud_qa.py     只跑检索，纯计算，秒级，不花钱
  本脚本                       跑完整链路（检索 + 生成 + LLM 裁判），花 LLM 额度

  两者用的是同一份 questions.json，所以数字可以并排看：
    检索层 Recall@5 高 而 生成层 Faithfulness 低 → 找到了但没答好
    两层都低                                  → 检索就是短板，先修检索

为什么按跳数分层抽样
------------------
  直接随机抽 10 条，很可能抽到 7 条单跳题（1doc 占三分之一但难度最低、
  指标最稳），结果看起来一片大好，多跳题的问题被藏起来。这里按 hop
  分层配额，保证 10 条里三档都有。

存档
----
  走 compare_configs(save=True)，格式与面板现有的 eval_*.json 完全一致，
  评估面板能直接回看。文件名 eval_YYYYmmdd_HHMMSS.json。

用法
----
    python scripts/eval_ragas_crud_qa.py --kb <kb_id>                # 默认抽 10 条
    python scripts/eval_ragas_crud_qa.py --kb <kb_id> --sample 30
    python scripts/eval_ragas_crud_qa.py --kb <kb_id> --top-k 8
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

QUESTIONS = PROJECT_ROOT / "data" / "eval_sets" / "crud_qa" / "questions.json"


def stratified_sample(cases: list[dict], total: int, seed: int = 42) -> list[dict]:
    """按 hop 分层抽样：把配额尽量平均分给 1/2/3 跳。"""
    by_hop: dict[int, list[dict]] = {}
    for c in cases:
        by_hop.setdefault(c.get("hop") or 0, []).append(c)

    hops = sorted(by_hop)
    if not hops:
        return []
    rnd = random.Random(seed)
    quota = {h: total // len(hops) for h in hops}
    for h in hops[: total % len(hops)]:  # 余数补给靠前的档
        quota[h] += 1

    picked: list[dict] = []
    for h in hops:
        pool = by_hop[h]
        n = min(quota[h], len(pool))
        picked.extend(rnd.sample(pool, n))

    # 某档不够时用其他档补齐，保证最终条数
    if len(picked) < total:
        rest = [c for c in cases if c not in picked]
        picked.extend(rnd.sample(rest, min(total - len(picked), len(rest))))
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description="CRUD-RAG 生成层 RAGAS 评测")
    ap.add_argument("--kb", required=True, help="知识库 ID")
    ap.add_argument("--sample", type=int, default=10, help="抽样条数（按跳数分层）")
    ap.add_argument("--top-k", type=int, default=5, help="检索召回深度")
    ap.add_argument("--seed", type=int, default=42, help="抽样种子（固定才能前后可比）")
    args = ap.parse_args()

    if not QUESTIONS.exists():
        sys.exit(f"找不到 {QUESTIONS}\n先跑 python scripts/build_crud_qa_dataset.py")
    with open(QUESTIONS, encoding="utf-8") as f:
        cases = (json.load(f).get("cases") or [])
    if not cases:
        sys.exit("题库为空")

    picked = stratified_sample(cases, args.sample, args.seed)
    from collections import Counter
    dist = Counter(c.get("hop") for c in picked)
    print(f"抽样 {len(picked)} 条，跳数分布 " +
          " / ".join(f"hop{k}={v}" for k, v in sorted(dist.items())))
    for c in picked:
        print(f"  · [{c['id']}] hop{c['hop']} {c['question'][:42]}")

    from src.database import get_kb
    from src.evaluation_ragas import compare_configs

    kb = get_kb(args.kb)
    if not kb:
        sys.exit(f"知识库不存在: {args.kb}")

    print(f"\n开始评测：模型 deepseek-chat 当裁判，top_k={args.top_k}")
    out = compare_configs(
        args.kb,
        picked,
        configs=[{"name": f"baseline top_k={args.top_k}", "top_k": args.top_k}],
        save=True,
    )

    if "error" in out:
        sys.exit(f"\n评测失败：{out['error']}")

    res = out["results"][0]
    m, sc = res["metrics"], res.get("scored_cases", {})
    print()
    print("=" * 58)
    print(f"RAGAS 生成层  |  {kb.get('name','')} ({args.kb})")
    print("=" * 58)
    labels = {
        "context_precision": "上下文精确率 CP",
        "context_recall": "上下文召回率 CR",
        "faithfulness": "忠实度 FA",
        "answer_relevancy": "答案相关性 AR",
    }
    for k, name in labels.items():
        if k in m:
            print(f"  {name:20} {m[k]:6.1f}   计分 {sc.get(k, 0)}/{len(picked)} 题")

    # 补算账本：首轮有多少题没算出分、补算救回了多少。
    # 没有这行，"计分 30/30"看不出是本来就顺，还是补算救回来的。
    short = {"context_precision": "CP", "context_recall": "CR",
             "faithfulness": "FA", "answer_relevancy": "AR"}
    rt = res.get("retry") or {}
    rec = {k: v for k, v in (rt.get("recovered") or {}).items() if v}
    if rec:
        detail = "、".join(f"{short.get(k, k)} {v} 题" for k, v in rec.items())
        print(f"  {'补算':20} 共 {rt.get('rounds_used', 1)} 轮，救回 {detail}")
    print("=" * 58)
    print(f"存档：data/eval_history/eval_*.json（本次 {out['timestamp']}）")


if __name__ == "__main__":
    main()
