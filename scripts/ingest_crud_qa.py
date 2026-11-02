#!/usr/bin/env python
"""把 CRUD-RAG 四件套灌进 Milvus 知识库 —— 让评测有库可查

为什么单独写一个脚本，不走 Web 上传接口
--------------------------------------
  corpus/ 有 3071 个 .txt。走 /api/upload 要 3071 次 HTTP 往返，
  每次都得重新建连接、重新过鉴权，而且失败只能一个文件一个文件重试。
  这里直接调底层的 parse_file → chunk_parsed → add_chunks，
  按批提交（默认 200 篇/批），一次 embedding 请求就能覆盖一批，
  中途断了只重跑没进库的那部分。

断点续传怎么判断
----------------
  Milvus 里每个 chunk 的 id 是 `{source}_chunk{i}`。启动时先拉一遍
  该库已有的 source 集合，已在库里的文档直接跳过。所以中断后重跑
  不会重复计费，也不会产生重复 chunk。

与 questions.json 的对应关系
---------------------------
  corpus 里每个文件名是 `doc_<md5前12位>.txt`，入库后 chunk 的 source
  字段就是 `doc_<hash>.txt`。questions.json 里的 gold_doc_ids 是
  `doc_<hash>`（不含扩展名）。两边靠 `Path(source).stem` 对齐——
  评测脚本取值时必须用同样的归一化，否则会全部判为未命中。

用法
----
    python scripts/ingest_crud_qa.py --dry-run        # 只统计，不建库
    python scripts/ingest_crud_qa.py                  # 全量灌库
    python scripts/ingest_crud_qa.py --limit 50       # 只灌 50 篇（快速验证链路）
    python scripts/ingest_crud_qa.py --kb-id <已有库>  # 往已有库里补（断点续传）

  灌完会打印 kb_id，喂给评测脚本：
    python scripts/eval_crud_qa.py --kb <kb_id>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "eval_sets" / "crud_qa"
QUESTIONS = DATA_DIR / "questions.json"
CORPUS_DIR = DATA_DIR / "corpus"

DEFAULT_KB_NAME = "CRUD-RAG 中文新闻评测库"
BATCH_DOCS = 200  # 每批提交的文档数

# 单条文本送 embedding 的硬上限（字符）。
# 实测 siliconflow 的 BAAI/bge-large-zh-v1.5：300 字通过、600 字报
# 400 / code 20015，模型 max_position_embeddings 是 512 token，
# 中文近似 1 字 1 token，所以留一点余量取 480。
EMBED_MAX_CHARS = 480


def load_corpus_list() -> list[dict]:
    if not QUESTIONS.exists():
        sys.exit(f"找不到 {QUESTIONS}\n先跑 python scripts/build_crud_qa_dataset.py")
    with open(QUESTIONS, encoding="utf-8") as f:
        meta = json.load(f)
    return meta.get("corpus") or []


def existing_sources(kb_id: str) -> set[str]:
    """已入库的 source 集合，用于断点续传。"""
    from src.vector_store import _collection_name, _get_client
    client = _get_client()
    name = _collection_name(kb_id)
    if not client.has_collection(name):
        return set()
    out: set[str] = set()
    # 只取 source 一个字段，避免把整段 text 拉回来
    it = client.query(collection_name=name, filter='chunk_index >= 0',
                      output_fields=["source"], limit=16384)
    for row in it:
        s = row.get("source")
        if s:
            out.add(s)
    return out


def enforce_embed_limit(chunks: list[dict], limit: int = EMBED_MAX_CHARS) -> list[dict]:
    """把超过 embedding 上限的 chunk 二次切分，并统一重排 chunk_index。

    为什么不能直接截断：截断会让块的后半段彻底检索不到，等于静默丢内容。
    二次切分保住全文，代价只是这一块的粒度变细。

    为什么必须重排 chunk_index：chunk 的 id 是 `{source}_chunk{i}`，
    切分后若沿用原 index 会撞主键，upsert 会把前一块覆盖掉。

    只影响超限的少数块（实测约 4.4%），其余原样保留，分块口径不变。
    """
    from src.chunker import split_text

    out: list[dict] = []
    for c in chunks:
        content = c.get("content") or ""
        if len(content) <= limit:
            out.append({**c, "chunk_index": len(out)})
            continue
        for sub in split_text(content, chunk_size=limit - 30, overlap=20):
            out.append({**c, "content": sub, "chunk_index": len(out)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="把 CRUD-RAG 语料灌入 Milvus")
    ap.add_argument("--dry-run", action="store_true", help="只统计不执行")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 篇")
    ap.add_argument("--kb-id", default=None, help="灌入已有知识库（断点续传）")
    ap.add_argument("--kb-name", default=DEFAULT_KB_NAME, help="新建库的名字")
    ap.add_argument("--batch", type=int, default=BATCH_DOCS, help="每批文档数")
    args = ap.parse_args()

    corpus = load_corpus_list()
    if args.limit:
        corpus = corpus[: args.limit]

    total_chars = sum(c.get("chars") or 0 for c in corpus)
    print(f"待处理文档   {len(corpus)} 篇 / {total_chars:,} 字")
    print(f"预计切片     ≈ {total_chars // 450} 个（按 500 字/块粗算）")

    if args.dry_run:
        print("\n[dry-run] 未写库。")
        return

    from src.chunker import chunk_parsed
    from src.database import add_document, create_kb, update_document_status
    from src.parser import parse_file
    from src.vector_store import add_chunks, create_collection, ensure_ready

    ready, detail = ensure_ready()
    if not ready:
        sys.exit(f"向量库不可用：{detail}")

    if args.kb_id:
        kb_id = args.kb_id
        print(f"灌入已有库  {kb_id}")
    else:
        kb = create_kb(args.kb_name, description="CRUD-RAG 中文新闻四件套评测集")
        kb_id = kb["id"]
        print(f"新建知识库  {kb_id}  {args.kb_name}")

    # 建库只写了 SQLite 记录，向量表的 collection 要单独建。
    # create_collection 内部有 has_collection 短路，重复调用是安全的。
    create_collection(kb_id)

    done = existing_sources(kb_id)
    if done:
        print(f"库内已有   {len(done)} 个 source，将跳过")

    pending = [c for c in corpus
               if Path(c["path"]).name not in done]
    print(f"本次待灌   {len(pending)} 篇\n")
    if not pending:
        print(f"全部已入库。kb_id = {kb_id}")
        return

    t0 = time.time()
    buf: list[dict] = []
    buf_docs: list[tuple[str, int]] = []  # (doc_id, chunk_count)
    ok_docs = ok_chunks = 0
    failed: list[str] = []

    def flush() -> None:
        nonlocal buf, buf_docs, ok_docs, ok_chunks
        if not buf:
            return
        # replace_source=False：整批新灌，库里本来就没有这些 source，
        # 省掉每条 source 一次 delete 查询
        add_chunks(kb_id, buf, replace_source=False)
        for doc_id, n in buf_docs:
            update_document_status(doc_id, "ready")
        ok_docs += len(buf_docs)
        ok_chunks += len(buf)
        buf, buf_docs = [], []

    for idx, item in enumerate(pending, 1):
        path = CORPUS_DIR.parent / item["path"]
        if not path.exists():
            failed.append(f"{item['doc_id']} 文件缺失")
            continue
        try:
            parsed = parse_file(str(path))
            if not parsed:
                failed.append(f"{item['doc_id']} 解析为空")
                continue
            chunks = chunk_parsed(parsed)
            if not chunks:
                failed.append(f"{item['doc_id']} 分块为空")
                continue
            chunks = enforce_embed_limit(chunks)
            doc_id = add_document(kb_id, path.name, path.stat().st_size)
            buf.extend(chunks)
            buf_docs.append((doc_id, len(chunks)))
        except Exception as e:  # 单篇失败不该拖垮整批
            failed.append(f"{item['doc_id']} {type(e).__name__}: {e}")
            continue

        if len(buf_docs) >= args.batch or idx == len(pending):
            flush()
            elapsed = time.time() - t0
            rate = ok_docs / elapsed if elapsed else 0
            left = len(pending) - idx
            eta = left / rate if rate else 0
            print(f"  [{idx}/{len(pending)}] 已入库 {ok_docs} 篇 / {ok_chunks} 切片 "
                  f"| {rate:.1f} 篇/秒 | 剩余约 {eta/60:.1f} 分钟", flush=True)

    print()
    print(f"完成：{ok_docs} 篇 / {ok_chunks} 个切片，用时 {(time.time()-t0)/60:.1f} 分钟")
    if failed:
        print(f"失败 {len(failed)} 篇：")
        for f in failed[:10]:
            print("  ·", f)
        if len(failed) > 10:
            print(f"  …另有 {len(failed)-10} 篇")

    print()
    print(f"kb_id = {kb_id}")
    print(f"下一步：python scripts/eval_crud_qa.py --kb {kb_id}")


if __name__ == "__main__":
    main()
