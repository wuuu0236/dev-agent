"""把 Chroma 时代的向量库原样搬到 Milvus（一次性迁移）。

为什么需要这个脚本：
  2026-10 把向量库从 Chroma（嵌入式）换成了 Milvus（独立服务），但换库只改了
  `src/vector_store.py` 的实现，**库里已有的 267 个 chunk 还留在 data/chroma/**。
  于是后端连得上 Milvus、却看不到任何 collection——表现就是「知识库列表全是 0、
  上传过的文档问不到」，也就是「库和接口没链接好」。

为什么直接搬向量、而不是用 reindex 重建：
  · Chroma 里存着当年算好的 1024 维向量，搬过去零成本；
    reindex 要重新解析 + 重新调 embedding API，267 段既花钱又慢。
  · **更关键：83cd2d0c 和 16684ef4 两个库的 data/uploads/ 是空的**（迁移前那版
    上传完就把原文删了）。reindex 只能从原文重建，这两库会直接丢 234 个 chunk。
    所以对存量数据，搬向量是唯一不丢数据的路径；reindex 留给以后调分块参数用。

安全性约定：
  · 默认**跳过 Milvus 里已存在的 collection**，绝不覆盖（避免误伤新写入的数据）。
    确需重建请显式加 --force。
  · 写入前先校验维度、并检查 VARCHAR 字段的 UTF-8 字节长度，任何一项不合格
    就整库放弃并报出元凶，不会写进去一半。
  · 搬完立刻用 count(*) 对账，数字对不上就非 0 退出。

用法：
  python scripts/migrate_to_milvus.py --dry-run     # 只看会搬什么，不写
  python scripts/migrate_to_milvus.py               # 全量迁移
  python scripts/migrate_to_milvus.py --kb 83cd2d0c # 只搬一个库
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EMBEDDING_DIM, PROJECT_ROOT as CFG_ROOT  # noqa: E402
from src.vector_store import (  # noqa: E402
    _SOURCE_MAX_LEN,
    _TEXT_MAX_LEN,
    _collection_name,
    _get_client,
    collection_count,
    create_collection,
)

# Chroma 的库目录（config.py 里已说明 CHROMA_DIR 不再被业务代码使用，仅作迁移源）
CHROMA_DIR = CFG_ROOT / "data" / "chroma"

# 单次 upsert 的行数。267 个 chunk 其实一次就能写完，但按批更稳（大库也不至于爆内存）
BATCH = 256


def _chroma_client():
    import chromadb

    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _read_all(col) -> tuple[list[str], list[list[float]], list[str], list[dict]]:
    """把 Chroma collection 全量读出来（分批，避免一次性拉爆内存）。"""
    ids, vecs, docs, metas = [], [], [], []
    offset = 0
    total = col.count()
    while offset < total:
        got = col.get(limit=BATCH, offset=offset,
                      include=["embeddings", "documents", "metadatas"])
        ids.extend(got["ids"])
        # Chroma 返回的是 numpy 数组，不能用 `or []` 兜底（ndarray 的真值有歧义）
        embs = got["embeddings"]
        vecs.extend([list(v) for v in embs] if embs is not None else [])
        docs.extend(got["documents"] if got["documents"] is not None else [])
        metas.extend(got["metadatas"] if got["metadatas"] is not None else [])
        offset += len(got["ids"])
        if not got["ids"]:
            break
    return ids, vecs, docs, metas


def _to_rows(ids, vecs, docs, metas) -> tuple[list[dict], list[str]]:
    """Chroma 记录 → Milvus 行。返回 (rows, 问题列表)。

    字段对应关系与 `src/vector_store._to_row` 完全一致，保证搬过去之后
    引用展示、邻域扩展、按来源删除这些上层能力照旧可用。
    """
    rows, problems = [], []
    for i, (_id, vec, doc, md) in enumerate(zip(ids, vecs, docs, metas)):
        md = md or {}
        source = str(md.get("source") or "")
        text = doc or ""
        row = {
            "id": str(_id),
            "vector": vec,
            "text": text,
            "source": source,
            "page": int(md.get("page") or 0),
            "chunk_index": int(md.get("chunk_index") or 0),
            "type": str(md.get("type") or "text"),
            "image": str(md.get("image") or ""),
        }
        # Milvus 的 VARCHAR 按 UTF-8 字节计长，超了写入会失败；在写之前查出来
        for field, limit in (("id", 512), ("source", _SOURCE_MAX_LEN),
                             ("text", _TEXT_MAX_LEN)):
            n = len(str(row[field]).encode("utf-8"))
            if n > limit:
                problems.append(f"{_id} 的 {field} 字段 {n} 字节 > 上限 {limit}")
        rows.append(row)
    return rows, problems


def _migrate_one(chroma, name: str, force: bool, dry: bool) -> dict:
    kb_id = name[3:] if name.startswith("kb_") else name
    result = {"kb": kb_id, "chroma": 0, "milvus_before": collection_count(kb_id),
              "written": 0, "skipped": "", "ok": False}

    col = chroma.get_collection(name)
    result["chroma"] = col.count()

    client = _get_client()
    target = _collection_name(kb_id)
    exists = client.has_collection(target)

    if exists and not force and not dry:
        result["skipped"] = "Milvus 里已存在同名 collection（默认不覆盖，需 --force）"
        result["ok"] = True
        return result

    ids, vecs, docs, metas = _read_all(col)
    if not ids:
        result["skipped"] = "源库为空"
        result["ok"] = True
        return result

    # 维度必须一致，否则写进去也检不出来（检索时会直接报维度错）
    bad_dims = {len(v) for v in vecs if len(v) != EMBEDDING_DIM}
    if bad_dims:
        result["skipped"] = f"维度不一致：源 {sorted(bad_dims)} vs 配置 {EMBEDDING_DIM}"
        return result

    rows, problems = _to_rows(ids, vecs, docs, metas)
    if problems:
        result["skipped"] = "字段超长，整库放弃：" + "；".join(problems[:3])
        return result

    if dry:
        result["written"] = len(rows)
        result["ok"] = True
        return result

    # create_collection 会「先删后建」，所以覆盖与否必须在上一步就问清楚
    create_collection(kb_id)
    for i in range(0, len(rows), BATCH):
        client.upsert(target, rows[i:i + BATCH])
    client.flush(target)

    result["written"] = len(rows)
    result["milvus_after"] = collection_count(kb_id)
    result["ok"] = result["milvus_after"] == result["chroma"]
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Chroma → Milvus 一次性数据迁移")
    ap.add_argument("--kb", help="只迁某个知识库 ID（如 83cd2d0c），默认全部")
    ap.add_argument("--force", action="store_true",
                    help="Milvus 已有同名 collection 时也覆盖（会先删后建）")
    ap.add_argument("--dry-run", action="store_true", help="只检查与统计，不写入")
    args = ap.parse_args()

    if not CHROMA_DIR.is_dir():
        print(f"[迁移] 找不到旧库目录：{CHROMA_DIR}")
        return 2

    chroma = _chroma_client()
    names = [c.name if hasattr(c, "name") else c for c in chroma.list_collections()]
    names = sorted(names)
    if args.kb:
        target = f"kb_{args.kb}"
        names = [n for n in names if n == target]
        if not names:
            print(f"[迁移] Chroma 里没有 {target}")
            return 2

    print(f"[迁移] 源：{CHROMA_DIR}")
    print(f"[迁移] 待处理 {len(names)} 个库，模式={'dry-run' if args.dry_run else '写入'}")
    print("-" * 78)

    results = [_migrate_one(chroma, n, args.force, args.dry_run) for n in names]

    total_src = total_dst = 0
    for r in results:
        total_src += r["chroma"]
        total_dst += r.get("milvus_after", 0)
        flag = "OK " if r["ok"] else "FAIL"
        extra = f"  跳过：{r['skipped']}" if r["skipped"] else ""
        after = r.get("milvus_after")
        after_s = f"→ Milvus {after}" if after is not None else ""
        print(f"[{flag}] kb_{r['kb']}  Chroma {r['chroma']:>4} → 写入 {r['written']:>4} {after_s}{extra}")
    print("-" * 78)
    print(f"[迁移] 源合计 {total_src} 条" + ("" if args.dry_run else f"，Milvus 合计 {total_dst} 条"))

    failed = [r for r in results if not r["ok"]]
    if failed:
        print(f"[迁移] {len(failed)} 个库失败，见上面 FAIL 行")
        return 1
    print("[迁移] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
