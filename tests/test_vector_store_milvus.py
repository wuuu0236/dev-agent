"""vector_store（Milvus 版）的行为测试。

⚠️ 这组测试**需要一个跑着的 Milvus 服务**（127.0.0.1:19530），所以是集成测试
而不是纯单元测试——CI 环境没有服务，必须跳过。

为什么不做成 monkeypatch 式的纯单元测试：
  Milvus 与 Chroma 的差异**全在服务端语义**里（过滤表达式、删除后的计数、
  一致性级别、upsert 行为）。用假客户端去测，恰好会把要验证的东西测没。
  而这次迁移踩到的两个真 bug（row_count 含墓碑、删除后计数虚高）都只有
  打到真服务才能发现。所以这组测试的定位是"带着真服务跑"。
"""
import pytest

from src import vector_store

KB = "test_milvus_unit"


def _milvus_ready() -> bool:
    try:
        from pymilvus import MilvusClient
        from src.config import MILVUS_URI
        MilvusClient(uri=MILVUS_URI).list_collections()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _milvus_ready(),
    reason="需要运行中的 Milvus 服务（docker compose -f deploy/milvus/docker-compose.yml up -d）",
)


@pytest.fixture
def kb(monkeypatch):
    """建一个干净的知识库，并短路真实 embedding 调用。

    向量固定成常量：这组测试验证的是存储 / 过滤 / 计数语义，与向量内容无关。
    """
    monkeypatch.setattr(vector_store, "embed_texts",
                        lambda texts: [[0.1, 0.2] * (vector_store.EMBEDDING_DIM // 2)
                                       for _ in texts])
    monkeypatch.setattr(vector_store, "embed_query",
                        lambda q: [0.1, 0.2] * (vector_store.EMBEDDING_DIM // 2))
    monkeypatch.setattr(vector_store, "_clear_query_cache", lambda kb_id: None)
    vector_store.create_collection(KB)
    yield KB
    vector_store.delete_collection(KB)


def _chunks(source: str, n: int, start: int = 0) -> list[dict]:
    return [
        {"content": f"{source} 的第 {i} 段内容", "source": source,
         "page": 1, "chunk_index": i, "type": "text"}
        for i in range(start, start + n)
    ]


def test_add_then_count(kb):
    vector_store.add_chunks(kb, _chunks("a.md", 3))
    assert vector_store.collection_count(kb) == 3


def test_count_after_delete_is_accurate(kb):
    """核心回归：删除后计数必须立刻下降。

    Chroma 版的 `collection.count()` 是准确的；Milvus 的
    `get_collection_stats()["row_count"]` 含墓碑、删了不降。若这里退化成
    用 stats，本测试会失败——而线上表现是 BM25 缓存不失效、已删内容仍被检索到。
    """
    vector_store.add_chunks(kb, _chunks("a.md", 3))
    vector_store.add_chunks(kb, _chunks("b.md", 2))
    assert vector_store.collection_count(kb) == 5

    removed = vector_store.delete_chunks_by_source(kb, "a.md")

    assert removed == 3
    assert vector_store.collection_count(kb) == 2


def test_delete_only_touches_target_source(kb):
    vector_store.add_chunks(kb, _chunks("a.md", 3))
    vector_store.add_chunks(kb, _chunks("b.md", 2))

    vector_store.delete_chunks_by_source(kb, "a.md")

    left = vector_store.get_all_chunks(kb)
    assert {c["source"] for c in left} == {"b.md"}
    assert len(left) == 2


def test_reupload_shorter_file_leaves_no_orphan(kb):
    """10 块重传成 6 块，尾部的 chunk6~9 必须消失（replace_source 的作用）。"""
    vector_store.add_chunks(kb, _chunks("a.md", 10))
    assert vector_store.collection_count(kb) == 10

    vector_store.add_chunks(kb, _chunks("a.md", 6))

    assert vector_store.collection_count(kb) == 6
    assert sorted(c["chunk_id"] for c in vector_store.get_all_chunks(kb)) == \
        [f"a.md_chunk{i}" for i in range(6)]


def test_get_chunks_by_source_range_returns_ascending(kb):
    vector_store.add_chunks(kb, _chunks("a.md", 10))
    vector_store.add_chunks(kb, _chunks("b.md", 5))

    got = vector_store.get_chunks_by_source_range(kb, "a.md", 2, 5)

    assert [c["chunk_index"] for c in got] == [2, 3, 4, 5]
    assert all(c["source"] == "a.md" for c in got)


def test_source_with_quote_does_not_break_filter(kb):
    """文件名带双引号时，过滤表达式不能被破坏（Milvus 特有风险：表达式是字符串拼的）。"""
    weird = 'my "特别" file.md'
    vector_store.add_chunks(kb, _chunks(weird, 2))

    assert vector_store.collection_count(kb) == 2
    assert vector_store.delete_chunks_by_source(kb, weird) == 2
    assert vector_store.collection_count(kb) == 0


def test_missing_collection_is_not_an_error(kb):
    vector_store.delete_collection(kb)
    assert vector_store.collection_count(kb) == 0
    assert vector_store.delete_chunks_by_source(kb, "a.md") == 0
    assert vector_store.get_all_chunks(kb) == []
    assert vector_store.search_similar(kb, "任意问题") == []


def test_check_embedding_dim_matches_config(kb):
    vector_store.add_chunks(kb, _chunks("a.md", 1))
    ok, msg = vector_store.check_embedding_dim(kb)
    assert ok and msg == ""


def test_delete_unknown_source_returns_zero(kb):
    vector_store.add_chunks(kb, _chunks("a.md", 2))
    assert vector_store.delete_chunks_by_source(kb, "ghost.md") == 0
    assert vector_store.collection_count(kb) == 2
