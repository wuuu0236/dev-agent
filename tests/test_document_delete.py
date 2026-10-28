"""文档删除的两侧一致性测试。

背景（这是个真实存在过的 bug）：
  documents 表（SQLite）存元数据，chunk 内容存向量库。原来的删除只跑了
  `DELETE FROM documents`，向量库里的 chunk 一个没动 —— 结果是文档从列表
  里消失、内容却仍然被检索到、答案里还在引用它（幽灵引用）。

这组测试锁住两条不变量：
  1. 按来源删除只影响该来源，不误伤同库其他文档
  2. 同来源重新入库是「替换」而非「叠加」——否则修订版变短时，尾部旧 chunk
     会因 id 没被覆盖而永久残留

2026-10 从 Chroma 迁到 Milvus 时重写了替身（FakeClient 等）：
  替身从"实现 Chroma 的 collection 对象"改成"实现 MilvusClient 的那几个方法"。
  被测的两条不变量一个字没变——变的是底层怎么存。
  ⚠️ 替身只用来隔离**外部服务依赖**（让 CI 无 Milvus 也能跑）；
  真服务上的行为一致性由 tests/test_vector_store_milvus.py 负责（需 Milvus 在线）。
"""
import pytest

from src import vector_store


def _match(expr, f) -> bool:
    """极简 Milvus 过滤表达式求值：只支持本测试用到的 `字段 == "值"` 与 && 连接。

    刻意不做得更通用——替身越像真数据库，越容易掩盖真实的语法差异。
    """
    for clause in expr.split("&&"):
        clause = clause.strip()
        if "==" not in clause:
            continue
        field, _, value = clause.partition("==")
        field = field.strip()
        value = value.strip().strip('"').replace('\\"', '"')
        if str(f.get(field, "")) != value:
            return False
    return True


class FakeMilvusClient:
    """内存版 MilvusClient，只实现这条链路用到的五个方法。

    语义按 Milvus 的真实行为对齐：
      · `query` 返回行字典列表（不是 Chroma 那种按列并行的 dict）
      · 删除用过滤表达式，不是主键列表
      · 计数走 `count(*)` 聚合——不能用"累计写入量"，
        真 Milvus 的 get_collection_stats().row_count 删除后不下降（见 vector_store 注释）
    """

    def __init__(self):
        self.cols: dict[str, dict[str, dict]] = {}   # name → {id: row}

    def has_collection(self, name):
        return name in self.cols

    def create_collection(self, name, schema=None, index_params=None):
        self.cols[name] = {}

    def drop_collection(self, name):
        self.cols.pop(name, None)

    def describe_collection(self, name):
        return {"fields": [{"name": "vector", "params": {"dim": 2}}]}

    def upsert(self, collection_name, rows, **kw):
        for r in rows:
            self.cols[collection_name][r["id"]] = dict(r)

    def query(self, collection_name, filter=None, output_fields=None, **kw):
        rows = [r for r in self.cols.get(collection_name, {}).values()
                if not filter or _match(filter, r)]
        if output_fields and output_fields[0].startswith("count("):
            return [{"count(*)": len(rows)}]
        return [dict(r) for r in rows]

    def delete(self, collection_name, filter=None, ids=None, **kw):
        col = self.cols.get(collection_name, {})
        targets = list(ids) if ids else [cid for cid, r in col.items()
                                         if _match(filter, r)]
        for cid in targets:
            col.pop(cid, None)
        return {"delete_count": len(targets)}

    def flush(self, collection_name, **kw):
        pass


@pytest.fixture
def fake_chroma(monkeypatch):
    """把 vector_store 的 Milvus 客户端换成内存实现，并短路掉真实 embedding 调用。

    夹具名保留 `fake_chroma`（历史名）：它现在提供的是 Milvus 替身，
    但改名会牵动所有用例的签名，收益只有"名字好看"。
    """
    client = FakeMilvusClient()
    monkeypatch.setattr(vector_store, "_get_client", lambda: client)
    monkeypatch.setattr(vector_store, "_clear_query_cache", lambda kb_id: None)
    # 向量化是外部 API，测试里只需要「有向量」这个事实（维度须与 schema 一致）
    monkeypatch.setattr(
        vector_store, "embed_texts",
        lambda texts: [[0.1, 0.2] for _ in texts],
    )
    return client


def _chunks(source: str, n: int) -> list[dict]:
    return [
        {"content": f"{source} 的第 {i} 段内容", "source": source,
         "page": 1, "chunk_index": i, "type": "text"}
        for i in range(n)
    ]


def _seed(client, kb_id: str, source: str, n: int):
    client.create_collection(f"kb_{kb_id}")
    vector_store.add_chunks(kb_id, _chunks(source, n))


# --- delete_chunks_by_source ---

def test_delete_removes_all_chunks_of_source(fake_chroma):
    _seed(fake_chroma, "kb1", "a.md", 3)
    assert vector_store.collection_count("kb1") == 3

    removed = vector_store.delete_chunks_by_source("kb1", "a.md")

    assert removed == 3
    assert vector_store.collection_count("kb1") == 0


def test_delete_only_touches_target_source(fake_chroma):
    """删 a.md 不能碰到 b.md —— 这是幽灵引用的反向风险：删多了等于数据丢失。"""
    _seed(fake_chroma, "kb1", "a.md", 3)
    vector_store.add_chunks("kb1", _chunks("b.md", 2))

    vector_store.delete_chunks_by_source("kb1", "a.md")

    remaining = vector_store.get_all_chunks("kb1")
    assert {c["source"] for c in remaining} == {"b.md"}
    assert len(remaining) == 2


def test_delete_missing_collection_is_not_an_error(fake_chroma):
    """库不存在 = 没有 chunk 要删，返回 0 而不是抛异常（删文档流程不能被它打断）。"""
    assert vector_store.delete_chunks_by_source("never-existed", "a.md") == 0


def test_delete_unknown_source_returns_zero(fake_chroma):
    _seed(fake_chroma, "kb1", "a.md", 2)
    assert vector_store.delete_chunks_by_source("kb1", "ghost.md") == 0
    assert vector_store.collection_count("kb1") == 2


# --- add_chunks 的 replace_source ---

def test_reupload_shorter_file_leaves_no_orphan_chunks(fake_chroma):
    """核心场景：10 块的文档重传成 6 块，第 7~10 块必须消失。

    chunk id 是 `{source}_chunk{i}`，若只做 upsert，新文件写不到 chunk6~9，
    这些旧内容会永远留在库里被检索到。
    """
    _seed(fake_chroma, "kb1", "a.md", 10)

    vector_store.add_chunks("kb1", _chunks("a.md", 6))

    assert vector_store.collection_count("kb1") == 6
    assert sorted(c["chunk_id"] for c in vector_store.get_all_chunks("kb1")) == \
        [f"a.md_chunk{i}" for i in range(6)]


def test_reupload_does_not_affect_other_sources(fake_chroma):
    _seed(fake_chroma, "kb1", "a.md", 3)
    vector_store.add_chunks("kb1", _chunks("b.md", 2))

    vector_store.add_chunks("kb1", _chunks("a.md", 1))

    assert vector_store.collection_count("kb1") == 3  # a 的 1 块 + b 的 2 块
    assert {c["source"] for c in vector_store.get_all_chunks("kb1")} == {"a.md", "b.md"}


def test_disabling_replace_demonstrates_the_orphan_bug(fake_chroma):
    """关掉替换后，变短的重传会残留旧 chunk —— 反证 replace_source 这一层的必要性。

    这不是"期望行为"，而是把 bug 本身钉在测试里：3 块变 1 块时，chunk1/chunk2
    因为 id 没被覆盖而留在库里，依然可被检索到。
    """
    _seed(fake_chroma, "kb1", "a.md", 3)

    vector_store.add_chunks("kb1", _chunks("a.md", 1), replace_source=False)

    ids = {c["chunk_id"] for c in vector_store.get_all_chunks("kb1")}
    assert vector_store.collection_count("kb1") == 3  # 1 个新的 + 2 个残留
    assert "a.md_chunk2" in ids                        # 残留的旧内容


# --- database.delete_document ---

def test_delete_document_returns_record_and_removes_row(tmp_path, monkeypatch):
    monkeypatch.setattr("src.database.DB_PATH", tmp_path / "t.db")
    from src.database import (init_db, create_kb, add_document,
                              delete_document, list_documents)

    init_db()
    kb = create_kb("测试库")
    doc_id = add_document(kb["id"], "a.md", 1234)

    rec = delete_document(doc_id)

    assert rec is not None
    assert rec["filename"] == "a.md"       # 上层要靠它去清 Chroma
    assert rec["kb_id"] == kb["id"]
    assert list_documents(kb["id"]) == []


def test_delete_document_missing_id_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr("src.database.DB_PATH", tmp_path / "t.db")
    from src.database import init_db, delete_document

    init_db()
    assert delete_document("no-such-id") is None
