"""
向量存储：基于 Milvus（原实现为 Chroma，2026-10 迁移）

每个知识库 = 一个 Milvus Collection，数据隔离。
Collection 命名规则：kb_{kb_id}

存储内容（每个 chunk = 一行）：
  - id:          `{source}_chunk{index}`（与迁移前一致，保持可追溯）
  - vector:      1024 维稠密向量（bge-large-zh-v1.5）
  - text:        chunk 文本内容
  - source/page/chunk_index/type/image: 用于引用展示与邻域扩展

为什么换 Milvus：
  Chroma 是嵌入式库，库文件跟进程绑在一起；Milvus 是独立服务，
  多副本 / 分区 / 标量过滤 / 一致性级别都是服务端的标准能力。

对外契约（迁移中刻意保持不变的那一层）：
  本模块的 9 个公开函数名、参数、返回值形状与 Chroma 版**完全一致**。
  上层的 pages / api / hybrid_retriever / context_expander / reindex 全部只调
  这些函数，因此换库对它们是透明的——唯一变的是这个文件怎么实现。
  唯一新增的公开函数是 `ensure_ready()`，用于把"服务是否可达"这件事
  报给界面，不属于原有契约。
"""
import os
import sys

from pymilvus import DataType, MilvusClient

from src.config import EMBEDDING_DIM, MILVUS_TOKEN, MILVUS_URI
from src.embeddings import embed_texts, embed_query

# --- 索引参数 ---
# 用 FLAT（暴力检索）而不是 HNSW/IVF：项目最大库只有一百多个 chunk，
# 暴力检索是**精确**的且零训练、零调参，HNSW 的近似召回反而会引入
# 「明明在库里却搜不到」的假阴性——迁移阶段引入这种噪声得不偿失。
# 数据量涨到十万级再换 HNSW 不迟（换索引只需重建一次，不动数据）。
_INDEX_TYPE = "FLAT"

# --- 标量字段上限 ---
# Milvus 的 VARCHAR 必须显式声明 max_length，超长会写入失败。
# 取值依据（迁移前实测的 5 个真实库）：最长 chunk id 35 字符、最长文件名 27 字符，
# 这里按 10 倍以上余量给，避免用户传一个超长文件名的 PDF 就写入失败。
_ID_MAX_LEN = 512
_SOURCE_MAX_LEN = 512
# 单个 chunk 正常 500 字（CHUNK_SIZE），给足余量：Milvus 按 UTF-8 字节算长度，
# 中文 3 字节/字，65535 字节 ≈ 2 万字以上，远超任何正常 chunk。
_TEXT_MAX_LEN = 8192
_TYPE_MAX_LEN = 32
_IMAGE_MAX_LEN = 1024

# --- 一致性级别 ---
# "Strong" = 写入立即可见。默认的 "Bounded" 允许写入后短暂查不到，
# 而知识库的使用方式是「刚上传完马上提问」，那种时序下会让用户以为上传失败。
# 实测代价可忽略（单机、单库百级 chunk）。
# ⚠️ 但本项目的 BM25 索引是**按 chunk 总数缓存的**，因此写入路径另外做了
# 一次显式 flush（见 _flush），确保写入返回时数据已落盘、落盘后总数才变化——
# 两者缺一都会出现「上传完了但问不到」。
_CONSISTENCY = "Strong"

# 写入后是否显式 flush。见 add_chunks 的说明。
_FLUSH_ON_WRITE = os.getenv("MILVUS_FLUSH_ON_WRITE", "true").lower() == "true"

_client = None  # 单例缓存：MilvusClient 持有 gRPC channel，重建有开销


def _get_client() -> MilvusClient:
    """获取 Milvus 客户端（进程内单例，只创建一次）。

    与 Chroma 版同样的理由：Streamlit 每次交互都会重跑脚本，若每次调用都新建
    客户端，会持续泄漏 gRPC 连接。所以进程内单例。
    """
    global _client
    if _client is None:
        _client = MilvusClient(uri=MILVUS_URI, token=MILVUS_TOKEN or None)
    return _client


def _collection_name(kb_id: str) -> str:
    """知识库 ID → Milvus Collection 名称。

    Milvus 对 collection 名有约束：只能用字母 / 数字 / 下划线，且不能以数字开头。
    知识库 ID 是 UUID（可能以数字开头）、或用户在旧版本建的名字，所以必须加
    `kb_` 前缀——这既满足约束，也与迁移前的 Chroma 命名保持一致。
    """
    return f"kb_{kb_id}"


def _build_schema():
    """构造 collection schema（字段与迁移前的 metadata 一一对应）。"""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=_ID_MAX_LEN)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
    schema.add_field("text", DataType.VARCHAR, max_length=_TEXT_MAX_LEN)
    schema.add_field("source", DataType.VARCHAR, max_length=_SOURCE_MAX_LEN)
    # page / chunk_index 用 INT64：Milvus 标量过滤对数值类型是原生支持，
    # 范围查询（邻域扩展）比字符串比较更直接。
    schema.add_field("page", DataType.INT64)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("type", DataType.VARCHAR, max_length=_TYPE_MAX_LEN)
    schema.add_field("image", DataType.VARCHAR, max_length=_IMAGE_MAX_LEN)
    return schema


def _filter_eq(field: str, value: str) -> str:
    """Milvus 标量过滤表达式：等值。

    与 Chroma 的 `where={"source": ...}` 的关键差别：Milvus 用**表达式字符串**。
    字符串值必须带双引号，且值里若本身含双引号会破坏表达式，这里统一转义。
    """
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'{field} == "{escaped}"'


def _escape_literal(value: str) -> str:
    """把字符串转成可安全嵌进 Milvus 过滤表达式的字面量。"""
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _to_row(kb_id: str, chunk: dict, vector: list[float]) -> dict:
    """把 chunk + 向量转成 Milvus 的一行。"""
    return {
        "id": f"{chunk['source']}_chunk{chunk['chunk_index']}",
        "vector": vector,
        "text": chunk["content"],
        "source": chunk["source"],
        "page": int(chunk.get("page") or 0),
        "chunk_index": int(chunk["chunk_index"]),
        "type": chunk.get("type") or "text",
        # Milvus 的 VARCHAR 不接受 None；空串表示"无图"（与迁移前一致）
        "image": chunk.get("image") or "",
    }


def _flush(kb_id: str) -> None:
    """把写入落盘（sealed segment）。

    为什么需要：本项目的 BM25 索引缓存键 = **chunk 总数**（见 hybrid_retriever）。
    若写入尚未落盘，`collection_count()` 会返回旧值，于是 BM25 缓存不失效、
    检索继续用旧关键词索引——表现就是「刚上传的文档问不到」。
    显式 flush 让「写入返回」与「总数变化」两件事同步发生。
    """
    if not _FLUSH_ON_WRITE:
        return
    try:
        _get_client().flush(_collection_name(kb_id))
    except Exception as e:
        # flush 失败不阻断写入（数据已进内存、最终仍会落盘），但要留痕
        print(f"[VectorStore] flush 失败 kb={kb_id}: {type(e).__name__}: {e}",
              file=sys.stderr, flush=True)


def ensure_ready() -> tuple[bool, str]:
    """检查 Milvus 服务是否可达，返回 (是否就绪, 给用户看的提示)。

    给界面用：Milvus 是独立服务（Docker），进程没起时所有检索都会失败。
    提前、明确地说出"服务没起"，比让用户面对一堆连接超时错误好。
    """
    try:
        _get_client().list_collections()
        return True, ""
    except Exception as e:
        return False, (
            f"连不上向量库服务（{MILVUS_URI}）。Milvus 是独立服务，"
            f"请先启动：docker compose -f deploy/milvus/docker-compose.yml up -d\n"
            f"错误详情：{type(e).__name__}: {e}"
        )


# ================================================================
# 以下 9 个函数是对外契约，签名与返回值形状与 Chroma 版保持一致
# ================================================================

def create_collection(kb_id: str):
    """为知识库创建空的向量集合（已存在则先删后建）。"""
    client = _get_client()
    name = _collection_name(kb_id)
    if client.has_collection(name):
        client.drop_collection(name)

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type=_INDEX_TYPE,
                           metric_type="COSINE")
    client.create_collection(name, schema=_build_schema(),
                             index_params=index_params)


def add_chunks(kb_id: str, chunks: list[dict], replace_source: bool = True):
    """
    将 chunk 列表写入向量库。

    chunks 格式：[{content, source, page, chunk_index}, ...]

    replace_source=True（默认）：写入前先清掉同来源的旧 chunk，让"重传同一份
    文件"等价于**替换**而不是叠加。必要的原因：chunk id 是 `{source}_chunk{i}`，
    重传修订版时若新文件更短（比如从 10 块变成 6 块），尾部 chunk6~9 的 id
    不会被覆盖，会作为旧内容永远留在库里被检索到。整库重建场景可传 False 省一次查询。

    幂等性保证：向量一定先算完才动旧数据，所以任何一次 embedding 失败都不会
    让已有内容受损（函数会直接抛异常，库里保持原样）。
    """
    if not chunks:
        return

    client = _get_client()
    name = _collection_name(kb_id)

    # 先算向量、再删旧块——**顺序不能反**。反过来的话，embedding 调用一旦失败
    # （网络抖动 / 额度用尽 / 超时），旧 chunk 已经删掉、新 chunk 又没写进去，
    # 这份文档就彻底从库里消失了。整库重建会把这个隐患放大成"整个库没了"。
    documents = [c["content"] for c in chunks]
    embeddings = embed_texts(documents)

    if replace_source:
        for src in {c["source"] for c in chunks}:
            delete_chunks_by_source(kb_id, src)

    rows = [_to_row(kb_id, c, e) for c, e in zip(chunks, embeddings)]
    # upsert 而不是 insert：chunk id 可能已存在（replace_source=False 的整库重建
    # 会重写同一批 id），insert 遇到重复主键会报错，upsert 则是幂等覆盖。
    client.upsert(name, rows)
    _flush(kb_id)

    # 知识库内容变化 → 语义缓存作废（等价"表被写入"清查询缓存）
    _clear_query_cache(kb_id)


def search_similar(kb_id: str, query: str, top_k: int = 5) -> list[dict]:
    """
    向量检索：在知识库中搜索与 query 最相似的 chunk。

    返回：[{content, source, page, type, image, chunk_index, score}, ...]
    score 是余弦相似度，越大越相关。
    """
    client = _get_client()
    name = _collection_name(kb_id)
    if not client.has_collection(name):
        return []

    # 检索查询走 embed_query（自动带 BGE 指令前缀）；文档入库走 embed_texts，不带前缀
    query_embedding = embed_query(query)

    results = client.search(
        collection_name=name,
        data=[query_embedding],
        limit=top_k,
        output_fields=["text", "source", "page", "type", "image", "chunk_index"],
        consistency_level=_CONSISTENCY,
    )

    out = []
    for hit in results[0]:
        ent = hit.get("entity", {})
        out.append({
            "content": ent.get("text", ""),
            "source": ent.get("source", ""),
            "page": ent.get("page", 0),
            "type": ent.get("type", "text"),
            "image": ent.get("image") or None,
            # chunk_index 透传：Parent-Child 邻域扩展要靠它定位相邻块
            "chunk_index": ent.get("chunk_index", 0),
            # Milvus 的 COSINE 直接返回**相似度**（1.0 = 完全同向），
            # 而 Chroma 返回的是距离、需要 `1 - distance` 换算。
            # 两者最终口径一致，所以 RETRIEVAL_MIN_SCORE=0.3 这个阈值不用动。
            "score": hit["distance"],
        })
    return out


def get_all_chunks(kb_id: str) -> list[dict]:
    """获取知识库中的所有 chunk（用于 BM25 检索和统计）"""
    client = _get_client()
    name = _collection_name(kb_id)
    if not client.has_collection(name):
        return []

    rows = client.query(
        collection_name=name,
        filter="id != \"\"",           # 全量：Milvus 的 query 需要显式过滤条件
        output_fields=["text", "source", "page", "type", "image", "chunk_index"],
        limit=16384,                   # 单次返回上限；本项目最大库 127 块，远够
        consistency_level=_CONSISTENCY,
    )

    return [
        {
            "content": r.get("text", ""),
            "source": r.get("source", ""),
            "page": r.get("page", 0),
            "type": r.get("type", "text"),
            "image": r.get("image") or None,
            "chunk_index": r.get("chunk_index", 0),
            "chunk_id": r.get("id", ""),
        }
        for r in rows
    ]


def get_chunks_by_source_range(kb_id: str, source: str,
                               start_idx: int, end_idx: int) -> list[dict]:
    """按 source 和 chunk_index 范围取 chunk（升序），Parent-Child 邻域扩展专用。

    为什么走标量过滤而不是把整库拉回来挑：扩展只发生在检索命中之后，
    每次命中按范围精准取，库大时也不至于为了扩 5 个块搬全库。
    """
    client = _get_client()
    name = _collection_name(kb_id)
    if not client.has_collection(name):
        return []

    expr = (f"source == {_escape_literal(source)} "
            f"&& chunk_index >= {int(start_idx)} && chunk_index <= {int(end_idx)}")
    rows = client.query(
        collection_name=name,
        filter=expr,
        output_fields=["text", "source", "page", "chunk_index"],
        limit=1024,
        consistency_level=_CONSISTENCY,
    )
    chunks = [
        {
            "content": r.get("text", ""),
            "source": r.get("source", ""),
            "page": r.get("page", 0),
            "chunk_index": r.get("chunk_index", 0),
        }
        for r in rows
    ]
    chunks.sort(key=lambda c: c["chunk_index"])
    return chunks


def _clear_query_cache(kb_id: str):
    """知识库内容变化时作废语义缓存。惰性 import，避免模块循环依赖。"""
    try:
        from src.query_cache import clear_kb_cache
        clear_kb_cache(kb_id)
    except Exception:
        pass  # 缓存模块不可用不影响主流程


def delete_collection(kb_id: str):
    """删除知识库对应的向量集合"""
    client = _get_client()
    try:
        if client.has_collection(_collection_name(kb_id)):
            client.drop_collection(_collection_name(kb_id))
    except Exception:
        pass
    _clear_query_cache(kb_id)


def delete_chunks_by_source(kb_id: str, source: str) -> int:
    """删除某个来源文件在向量库中的全部 chunk，返回实际删除条数。

    为什么需要它：documents 表（SQLite）记录的只是元数据，chunk 内容存在
    向量库里。只删 SQLite 不删向量库，会出现"文档从列表消失、内容却仍被
    检索到并被引用"的幽灵引用——用户以为删干净了，答案里却还在引用它。

    为什么按 source 删、而不是按 id 前缀删：chunk id 是 `{source}_chunk{i}`，
    看着能前缀匹配，但文件名含特殊字符、或同名文件互相覆盖时会失准；
    source 是入库时写进字段的精确值，过滤最可靠。
    """
    client = _get_client()
    name = _collection_name(kb_id)
    try:
        if not client.has_collection(name):
            return 0  # 库不存在 = 没有 chunk 要删，不视为错误
        expr = _filter_eq("source", source)
        got = client.query(collection_name=name, filter=expr,
                           output_fields=["id"], limit=16384)
        ids = [r["id"] for r in got]
        if not ids:
            return 0
        # Milvus 按主键删除用 filter 表达式，不支持直接传 id 列表
        client.delete(collection_name=name, filter=expr)
        _flush(kb_id)
        _clear_query_cache(kb_id)  # 内容变了，语义缓存作废
        return len(ids)
    except Exception as e:
        print(f"[VectorStore] 按来源删除失败 source={source}: {type(e).__name__}: {e}",
              file=sys.stderr, flush=True)
        return 0


def collection_count(kb_id: str) -> int:
    """知识库中 chunk 的数量。

    ⚠️ 不能用 `get_collection_stats()["row_count"]`——它统计的是**累计写入量减去
    已压实的删除量**，删除后墓碑还在 segment 里，这个数会虚高。
    实测（插 4 条 x + 2 条 y，删掉 x 之后）：row_count 仍报 6，而实际只剩 2 条。
    本项目的 BM25 索引缓存键正是这个数，虚高会导致"文档删了但关键词索引没重建"，
    已删内容继续被检索到——就是幽灵引用。所以改用 count(*) 聚合，它走的是
    已删除过滤后的真实行数。
    """
    client = _get_client()
    try:
        name = _collection_name(kb_id)
        if not client.has_collection(name):
            return 0
        rows = client.query(collection_name=name, filter='id != ""',
                            output_fields=["count(*)"])
        return int(rows[0]["count(*)"]) if rows else 0
    except Exception:
        return 0


def count_by_source(kb_id: str, source: str) -> int:
    """某个来源文件当前在库里的 chunk 数（给界面做上传前后对账）。

    与 collection_count 同理用 count(*) 聚合；写 here 而不是让调用方自己
    过滤，是因为 Milvus 的过滤表达式需要转义、不该散落到上层。
    """
    client = _get_client()
    try:
        name = _collection_name(kb_id)
        if not client.has_collection(name):
            return 0
        rows = client.query(collection_name=name,
                            filter=_filter_eq("source", source),
                            output_fields=["count(*)"])
        return int(rows[0]["count(*)"]) if rows else 0
    except Exception:
        return 0


def check_embedding_dim(kb_id: str) -> tuple[bool, str]:
    """检查知识库 embedding 维度是否与当前配置一致。

    不一致说明这个库是用旧模型建的（如 text2vec 768 维），当前 bge-large 1024 维
    检索时会抛 dimension 错误。返回 (是否兼容, 提示)。
    """
    try:
        client = _get_client()
        name = _collection_name(kb_id)
        if not client.has_collection(name):
            return True, ""  # 空库无需检查
        desc = client.describe_collection(name)
        for field in desc.get("fields", []):
            if field.get("name") == "vector":
                params = field.get("params", {}) or {}
                dim = int(params.get("dim", 0))
                if dim == 0 or dim == EMBEDDING_DIM:
                    return True, ""
                return False, (
                    f"该知识库用 {dim} 维 embedding 模型构建，当前模型输出 {EMBEDDING_DIM} 维，"
                    f"检索会报维度不匹配。请用当前模型重新上传文档重建此库。"
                )
        return True, ""
    except Exception:
        return True, ""  # 无法检查则放行，让实际检索报错
