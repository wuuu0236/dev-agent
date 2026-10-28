"""
全局配置：路径、模型、超参数
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- 项目路径 ---
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "datalens.db"
UPLOAD_DIR = DATA_DIR / "uploads"

# 确保目录存在
for d in [DATA_DIR, UPLOAD_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- 向量库（Milvus，2026-10 由 Chroma 迁移而来）---
# Milvus 是**独立服务**（Docker 容器），不再像 Chroma 那样是本机的库目录，
# 因此这里配的是服务地址而不是路径。
# 启动：docker compose -f deploy/milvus/docker-compose.yml up -d
# 旧配置 CHROMA_DIR 已不再被任何代码使用；`data/chroma/` 目录保留不删，
# 它是迁移前的数据原文，万一 Milvus 侧出问题可以对照排查（见 scripts/migrate_to_milvus.py）。
MILVUS_URI = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")
# Milvus 未开鉴权时这一项**本就该是没有的**，所以默认值用 None 而不是空串——
# 空串 vs 缺失在 Milvus 客户端里等价（实测两者都能连上），但 None 让
# 「可选」这个语义写在类型上，也让 .env.example 不必写 `MILVUS_TOKEN=` 这种
# 会覆盖默认值的空赋值（见 tests/test_env_example.py 的 TestNoAssignmentTraps）。
# 部署成需要鉴权的实例（或换 Zilliz Cloud）时，在此填 "用户名:密码"。
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN") or ""


def kb_upload_dir(kb_id: str) -> Path:
    """某个知识库的原始文件目录：`data/uploads/{kb_id}/`。

    为什么按知识库分目录：不同知识库可能有同名文件（`README.md` 到处都是），
    平铺在一个目录里会互相覆盖。

    为什么原始文件要留存：**没有原文就没法重建索引**。改分块参数、换嵌入模型之后
    想让老文档应用新规则，唯一的前提是原文还在——重新上传要求用户手上还有文件，
    而重建索引只是一次计算。此前的实现把非图片文件在上传后直接删掉了，
    等于永久放弃了这项能力（见 2026-09-14 的重建索引改造）。
    """
    d = UPLOAD_DIR / kb_id
    d.mkdir(parents=True, exist_ok=True)
    return d

# --- LLM 配置 ---
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_TEMPERATURE = 0.3  # RAG 场景用低温度，减少幻觉

# --- 推理后端 ---
# "cloud"  → 走 DeepSeek 等云端 API（默认，已部署 Demo 行为不变）
# "ollama" → 走本地 Ollama，实现私有化 / 离线 / 数据不出域
LLM_BACKEND = os.getenv("LLM_BACKEND", "cloud")

# --- Ollama 私有化后端（仅 LLM_BACKEND=ollama 时生效）---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:7b")
# 视觉模型：填了才在命中图片块时调用本地视觉模型"真看图"；留空则图片只用 OCR 文字
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "")

# --- Embedding 后端 ---
# "cloud"  → 硅基流动 API（默认，零下载、秒级响应）
# "ollama" → 本地 Ollama embedding（如 nomic-embed-text），实现完全离线索引
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "cloud")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# --- 多模态 / OCR ---
# 是否对图片、扫描版 PDF 做本地 OCR（RapidOCR，纯 CPU、数据不出域）
ENABLE_OCR = os.getenv("ENABLE_OCR", "true").lower() == "true"
# 图片类型扩展名（解析层与上传层共用）
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".webp"]

# --- Embedding API ---
# 使用硅基流动 Embedding API，不需要下载本地模型
# Streamlit Cloud 上不会卡进度条
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", LLM_API_KEY)
EMBEDDING_API_BASE = os.getenv("EMBEDDING_API_BASE", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
EMBEDDING_DIM = 1024  # BGE-large-zh 输出 1024 维

# --- Chunk 配置 ---
CHUNK_SIZE = 500       # 每个 chunk 的字符数
CHUNK_OVERLAP = 50     # 相邻 chunk 重叠的字符数
# 标题树分块（对标 MaxKB）：按 Markdown 标题切段，段内再滑窗；小于该长度的段并入相邻段
# 默认关闭——2026-09-11 实测（同源 14 篇 md，新库 16684ef4 vs 旧库 83cd2d0c）：
#   Recall@5 0.960→0.940 / Hit@1 0.840→0.800 / MRR 0.887→0.873，四项全降或持平。
# 原因：md 语料的标题文字本就在正文里，路径前缀是冗余；且按 500 字打包后粒度与滑窗无异。
# 该策略的收益场景是 PDF/Word（原文无结构标题），拿到真实 PDF 样本后应重开并复测。
CHUNK_TREE_ENABLED = os.getenv("CHUNK_TREE_ENABLED", "false").lower() == "true"
CHUNK_MIN_SIZE = int(os.getenv("CHUNK_MIN_SIZE", "120"))  # 过短段落合并阈值
CHUNK_PATH_SEP = os.getenv("CHUNK_PATH_SEP", " > ")       # 标题路径分隔符
CHUNK_PATH_MAXLEN = int(os.getenv("CHUNK_PATH_MAXLEN", "120"))  # 路径前缀最长字符数

# --- 检索配置 ---
TOP_K_RETRIEVE = 5     # 检索返回的文档数
RAG_HISTORY_TURNS = 6  # 注入的最近对话条数（按消息条数切，非严格"轮"；Web 与 API 两条路径一致）

# 引用来源展示的原文片段长度（字符）。
# 为什么要有：引用只写"文件名 + 页码"是没法核实的——用户看不到原文，也就无从判断
# 模型是在照实回答还是在拿别的内容硬编。带上命中原文，引用才真的可验证。
SOURCE_SNIPPET_CHARS = int(os.getenv("SOURCE_SNIPPET_CHARS", "300"))

# 候选池大小：粗排阶段先捞多少条给精排用。
# 这是「粗排 → 精排」架构的前提——召回只取 top_k 的话，精排再准也只能
# 从这几条里挑；必须先多捞，精排才有发挥空间。
# 设为 0 表示自动 = top_k * 10（top_k=5 时捞 50 条）。
RETRIEVE_CANDIDATES = int(os.getenv("RETRIEVE_CANDIDATES", "0"))

# --- 查询改写（追问消解）---
# 为什么需要：多轮追问「那第二点呢」直接拿去检索是捞不到东西的——指代没被消解。
# 历史本来就在手（pages/3 传了 history），但此前只接进生成阶段，检索那一行吃的
# 还是原始字符串。本开关让检索前多一层改写：历史 + 当前问题 → 一句自包含的查询。
# 只在有历史时触发（单轮独立提问直接返回原 query，零成本），失败/空/超长一律
# 退回原 query，与 reranker 同一套降级策略，不阻断问答。
# 代价：每次追问多一次 LLM 调用（约 0.3–1s）。要跑对照设 QUERY_REWRITE_ENABLED=false。
QUERY_REWRITE_ENABLED = os.getenv("QUERY_REWRITE_ENABLED", "true").lower() == "true"
QUERY_REWRITE_MAX_CHARS = int(os.getenv("QUERY_REWRITE_MAX_CHARS", "200"))  # 超长视为"开始答题"而非改写

# --- Rerank 精排（交叉编码）---
# 为什么需要：向量检索是「双塔」——query 和 doc 分开编码成向量再比余弦，
# 快但两者从未见过面，丢失词级交互；reranker 是「交叉编码」——把 query 和
# doc 拼在一起过一遍模型，直接输出相关性分数，准但慢，只能对小候选集用。
# 所以架构是：粗排（双塔捞候选池）→ 精排（交叉编码挑最终 top_k）。
# 另一个关键差别：reranker 的分数有绝对意义（实测相关 0.86 / 不相关 0.00002），
# 而 RRF 分数 1/(60+rank) 无绝对意义——所以「相似度阈值拒答」应该建在
# rerank 分数上，不是建在 RRF 分数上。
# 默认开启（2026-09-14 改为 true）——依据 2026-09-13 的 A/B 实测：
#   同库同脚本（kb 83cd2d0c，27 条测试集），只切这一个开关：
#   Recall@5 0.960→1.000 / Hit@5 0.960→1.000 / Hit@1 0.840→0.920 / MRR 0.887→0.960
#   「未完全命中」列表清空，老大难 q05（答案在库里但排不到第一）被修复。
# 代价：每次检索多一次 API 调用（延迟 + 费用）。要跑无精排的对照，
# 设 RERANK_ENABLED=false，或评测时用 scripts/eval_retrieval.py --no-rerank。
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_API_KEY = os.getenv("RERANK_API_KEY", EMBEDDING_API_KEY)
RERANK_API_BASE = os.getenv("RERANK_API_BASE", EMBEDDING_API_BASE)
RERANK_TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "60"))
RERANK_MAX_DOC_CHARS = int(os.getenv("RERANK_MAX_DOC_CHARS", "1500"))  # 单条送审文本上限，防超长

# --- 检索质量门控（阈值拒答）---
# 为什么需要：不管检索到什么，top_k 都会被塞进 prompt。库里没有答案时，模型面对
# 一堆不相关的「参考文档」仍会努力编一个——这是幻觉最直接的来源。
# 为什么建在精排分数上：精排（交叉编码）分数有绝对意义（相关 0.6+ / 不相关 <0.01），
# RRF 分数是 1/(60+rank) 只有相对顺序、没有阈值可言。上面 rerank 那节早就论证过，
# 这里把它落地。
# 阈值依据（kb 83cd2d0c，2026-09-14 实测精排 top1）：
#   可答：0.620（「混合检索是怎么做的」）；历史正样本最低 0.578
#   不可答：≤0.125（「你好」0.125 /「你能做什么」0.122 /「1+1 等于几」0.091 /
#          「帮我写首诗」0.010 /「今天天气」0.001）；已知负样本最高 0.0005
# 取 0.3：不可答的全部拦下，可答的留约 2 倍余量（宁漏拒、不误拒）。
# 注意阈值的语义是「检索结果能否支撑回答」，不是「问题该不该问」；
# 设为 0 或负数即关闭门控（行为与改动前一致）。
# 未命中时的处理：不把低分上下文喂给 LLM，改由 NO_CONTEXT_SYSTEM_PROMPT 如实说明。
RETRIEVAL_MIN_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.3"))

# --- 高相似直接返回（跳过 LLM）---
# 精排最高分超过该阈值时，跳过 LLM 生成、把 top1 原文直接作为答案返回。
# 省一次 LLM 调用（延迟与账单），且**原文即答案 = 零幻觉**——分数高到这个程度，
# 说明库里有一段几乎就是答案本身的内容，再让模型转述只会引入转述误差。
# 必须显著高于门控阈值 0.3：门控管「能不能答」，这里管「答案已经白给到不用答」。
# 已知代价：回答是原文照搬，不带综合与语气；追问场景下观感可能生硬。
DIRECT_RETURN_ENABLED = os.getenv("DIRECT_RETURN_ENABLED", "false").lower() == "true"
DIRECT_RETURN_THRESHOLD = float(os.getenv("DIRECT_RETURN_THRESHOLD", "0.92"))

# --- Contextual Retrieval（入库前给 chunk 生成文档级上下文）---
# 原理：入库时用 LLM 给每个 chunk 生成一句「这个片段在整篇文档里的位置和语境」，
# 以 `[描述] ` 前缀拼在 chunk 内容前面再嵌入——半截语境的 chunk（"循环一直持续"）
# 不再仅凭字面误命中，Anthropic 实测能显著降低检索失败率。
# ⚠️ 成本：入库时**每个 chunk 一次 LLM 调用**（时间与账单随 chunk 数线性增长），
# 检索阶段零额外开销。默认关闭，适合"传一次、查很久"的库；频繁换文档的库慎开。
CONTEXTUAL_RETRIEVAL_ENABLED = os.getenv("CONTEXTUAL_RETRIEVAL_ENABLED", "false").lower() == "true"
CONTEXTUAL_MODEL = os.getenv("CONTEXTUAL_MODEL", "deepseek-chat")  # 生成上下文用的便宜模型即可
CONTEXTUAL_DOCUMENT_MAX_CHARS = int(os.getenv("CONTEXTUAL_DOCUMENT_MAX_CHARS", "8000"))  # 送审原文截断长度

# --- Multi-Query 查询扩展（检索侧，默认关）---
# 原理：检索前把问题改写成 N 个不同角度的等价表述，各召回一路，RRF 跨查询
# 融合后**精排只做一次**。弥补单一表述召不全的问题（向量检索对措辞敏感：
# 换个说法可能命中的块完全不同，多角度能把这个方差平均掉）。
# 成本：每问多一次 LLM 调用（生成扩展）+ N 路粗排（embedding 次数翻倍，
# 但向量检索毫秒级可忽略）；精排账单不变。与 query_rewrite 的分工：
# rewrite 管指代消解（先），expand 管表述多样性（后）。
QUERY_EXPANSION_ENABLED = os.getenv("QUERY_EXPANSION_ENABLED", "false").lower() == "true"
QUERY_EXPANSION_COUNT = int(os.getenv("QUERY_EXPANSION_COUNT", "3"))  # 含原始 query 在内的总查询数

# --- CRAG 生成后自检（默认关）---
# 原理：答案生成后让模型判断「答案是否真的基于上下文」（1-5 分），
# 低于阈值就用更严格的 prompt 重试一次（重试后取分高者）。
# 与 answer_gate 的分工：门控管进门（检索质量不够不喂模型），自检管出门
# （答案已生成，回头查它有没有编）。失败即放行——验证器挂了不能阻断回答。
# 成本：每问多一次 max_tokens=5 的打分调用；低于阈值才额外付一次完整重试生成。
ANSWER_VERIFY_ENABLED = os.getenv("ANSWER_VERIFY_ENABLED", "false").lower() == "true"
ANSWER_VERIFY_THRESHOLD = int(os.getenv("ANSWER_VERIFY_THRESHOLD", "3"))  # 低于该分触发严格重试

# --- Adaptive Routing 查询路由（检索前分流，默认关）---
# 原理：检索之前判断问题类型——chitchat 闲聊不走 RAG（省下整条检索链路）/
# simple 正常检索 / multi-hop 拆成子问题联合检索（复用 search_multi，精排一次）。
# 三层结构：规则引擎（零成本拦明显闲聊）→ LLM 分类（兜底）→ 多跳分解。
# 与 answer_gate 分工：路由管「要不要检索」，门控管「检索结果配不配回答」，
# 互不替代——门控仍是检索后的最后防线。
# 成本：规则命中零成本；未命中时每问多一次 max_tokens=10 的分类调用；
# multi-hop 额外付一次分解调用 + 多路粗排。失败一律按 simple 降级。
ADAPTIVE_ROUTING_ENABLED = os.getenv("ADAPTIVE_ROUTING_ENABLED", "false").lower() == "true"

# --- Parent-Child 邻域扩展（检索用小块、生成用大块，默认关）---
# 原理：精排命中后按 source + chunk_index 把相邻块拉回来合并成邻域大块再给
# LLM——小块检索准（500 字块语义聚焦），大块生成全（答案不缺前后文）。
# 无数据库变更：metadata 本就存着 chunk_index。命中原文存进 original_content，
# 引用展示仍显示精排命中的原始 chunk（citations 优先取它）。
# 成本：检索阶段零额外 API；每次命中多一次 Chroma 范围查询（本地毫秒级）。
CONTEXT_EXPANSION_ENABLED = os.getenv("CONTEXT_EXPANSION_ENABLED", "false").lower() == "true"
CONTEXT_EXPAND_NEIGHBORS = int(os.getenv("CONTEXT_EXPAND_NEIGHBORS", "2"))  # 前后各取几块
CONTEXT_EXPAND_MAX_CHARS = int(os.getenv("CONTEXT_EXPAND_MAX_CHARS", "2000"))  # 合并文本上限

# --- 语义缓存（RAG 问答路径）---
# 原理：问题转向量，与缓存问题算余弦相似度，超过阈值命中则秒回、不调模型。
# 失效：知识库文档变化时清空该库缓存（见 vector_store 的 clear_kb_cache 钩子）。
QUERY_CACHE_ENABLED = os.getenv("QUERY_CACHE_ENABLED", "true").lower() == "true"
QUERY_CACHE_THRESHOLD = float(os.getenv("QUERY_CACHE_THRESHOLD", "0.90"))  # 语义命中阈值
QUERY_CACHE_MAX_PER_KB = 200  # 每知识库缓存上限（条），超限删最旧

# --- 问答日志（反馈环 P0：黑匣子）---
# 为什么需要：RAG 的失败**不可自证**——检索没命中、库里根本没有，模型不报错，
# 它拿手里的低分上下文编一个读起来很通顺的答案。门控能挡住"整库都没有"，
# 挡不住"库里有、只是没检索到"，而这两种失败在系统内部长得一模一样。
# 没有现场快照，用户说"这条答错了"也无法归因——你看不到当时检索了什么、
# 分数多少、门控有没有拦，等于什么都没说。
# 独立价值（不需要用户点任何按钮）：grounded=0 的记录天然就是一份
# 「用户问了、但库里的东西没撑住」的清单，按 gate_score 还能分成两类完全
# 不同的待办——0.2~0.3 是"检索没调好"，<0.1 是"该补文档"。混在一起看，
# 就会去调一个根本没调错的参数。
# 关闭时行为与加日志之前完全一致（旁路，绝不阻断问答）。
ANSWER_LOG_ENABLED = os.getenv("ANSWER_LOG_ENABLED", "true").lower() == "true"
ANSWER_LOG_MAX_PER_KB = int(os.getenv("ANSWER_LOG_MAX_PER_KB", "500"))  # 每库上限，超限按规则淘汰
ANSWER_LOG_MAX_HITS = int(os.getenv("ANSWER_LOG_MAX_HITS", "8"))        # 快照最多存几条命中（控制体积）
ANSWER_LOG_HIT_CHARS = int(os.getenv("ANSWER_LOG_HIT_CHARS", "200"))    # 每条命中的原文片段长度

# --- 反馈回流（反馈环 P2：把「这次答错了」变成「下次不一样」）---
# 👎 落在一条**命中缓存**的记录上时，自动作废那条缓存。
#
# 为什么只有这一档可以自动、其余两档必须人工：判据不是"改动重不重要"，而是
# **"改错了能不能撤"**。
#   · 作废一条缓存 → 完全可逆（最坏结果是下次重算一遍）→ 自动
#   · 补知识库原文 → 半可逆（能删，但索引要重跑）→ 人工确认
#   · 写进评测集   → 影响面大（所有历史 A/B 基线从此不可比）→ 一键 + 人工填答案
#
# 注意这件事的价值不对称：一条被 👎 的缓存记录意味着"错的答案被缓存了，会持续
# 错下去"——同一个人不会再问第二遍，所以它自己永远不会被纠正。这是唯一有机会
# 被自动修掉的一类错。
FEEDBACK_CACHE_PURGE_ENABLED = os.getenv("FEEDBACK_CACHE_PURGE_ENABLED", "true").lower() == "true"

# --- 混合检索（BM25 关键词 + 稠密向量 + RRF 融合）---
# 为什么需要两路：
#   · 稠密向量（双塔）擅长语义——问法和原文用词不同也能捞到。但对**专有名词**
#     很弱：Dockerfile、requirements.txt、基金代码 025490 这类词没有语义邻居，
#     向量空间里跟周围词几乎没区别，容易被平均掉。
#   · BM25 靠词面精确匹配，正是上面这类词的强项；但换个近义词就完全搜不到。
#   两者互补，这是「混合检索」的全部理由。
#
# 融合方式 RRF（倒数排名融合）：
#   score = VECTOR_WEIGHT/(60 + vector_rank) + BM25_WEIGHT/(60 + bm25_rank)
#   为什么按排名而不是按分数：BM25 分数无上界（可到十几），余弦相似度在 [-1,1]，
#   两者量纲完全不可比，直接加权求和没有意义。换成排名就都是「第几名」，
#   可以安全相加。60 是平滑常数，压低头部名次的权重差。
#
# 权重为 0 即关闭该路。BM25_WEIGHT=0 时 `_get_bm25()` 直接短路——
# 建索引要从 Chroma 拉全量 chunk 再逐条 jieba 分词，成本不低，而融合贡献是
# 0/(60+rank)=0，纯属白算，所以连索引都不建。
#
# 取值依据（2026-09-14 A/B 实测，同库 83cd2d0c / 同 26 条测试集 / 精排开，
# 只切 BM25_WEIGHT 这一个变量）：
#   Recall@5 / Hit@5 / Hit@1 / MRR —— 两组**完全一致**，都是 1.000/1.000/0.917/0.958。
#   候选池：BM25 每问平均送来 41.8 条，其中 15.1 条是向量 top50 完全没给到的
#   （25/26 道题都有）；精排送审条数 50 → 50（融合后已截断回候选池），
#   精排批次数 2 → 2 → **代价零增加**。
#   即：本测试集上"零代价、零排名变化"，价值不在分数而在**能力覆盖**——
#   补的是词面精确匹配这条腿（专有名词 Dockerfile / requirements.txt / 基金代码
#   这类词在向量空间里没有语义邻居）。本测试集全是自然语言问句，压不到这一点，
#   所以测不出差异——这正是它此前被误判为"不如纯向量"的原因。
#
# 代价（实测，108 chunk 库）：
#   · 精排 API：**零增加**（融合后截断回候选池，池 50→50、批次数 2→2）。
#   · 延迟：其余每一问 +30~60 ms；**冷启动第一问 +527 ms**（≈ jieba 词典初始化
#     0.54 s），且每次文档增删后 BM25 索引缓存失效会再吃一次构建
#     （108 chunk 全量分词 96 ms + 建索引 3 ms）。
#     → 索引按"chunk 总数"做缓存键，所以这两个数都随库大小线性增长。
#
# ⚠️ 评测这个开关时别拿精排分数做判据：实测精排 API 对同一批输入连调三次，
#   分数抖动可达 ±0.01（50 条里 30 条差异 >1e-4），但**前 5 名排序完全一致**。
#   所以只有排名类指标（Recall / Hit@K / MRR）可信，分数绝对值的小幅变化是噪声。
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "1"))
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "1"))

# --- 安全配置 ---
MAX_FILE_SIZE_MB = 20  # 上传文件大小限制
ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md", ".csv",
                      ".png", ".jpg", ".jpeg", ".bmp", ".webp"]  # 末尾为图片类型

# --- 认证与权限（多用户，见 docs/technical-optimization-plan.md 第一章）---
# ⚠️ 下面三个默认值都是**开发默认**，任何可能被外网访问的部署都必须覆盖：
#   · JWT_SECRET 的默认值写在源码里 → 任何人都能自己签一个合法 token
#   · ADMIN_PASSWORD 默认 changeme → 等于没有密码
# 之所以仍留默认值：让 clone 下来第一次启动就能跑通（否则第一步就卡在登录页）。
# 首次启动建管理员时读取 ADMIN_*，之后改这两个变量不会改已存在账号的密码。
JWT_SECRET = os.getenv("JWT_SECRET", "datalens-dev-secret-do-not-use-in-prod")
JWT_ALGORITHM = "HS256"  # 不做成 env：换算法要同时改签发与校验两侧，不适合单独配
JWT_EXPIRE_HOURS = int(os.getenv("JWT_EXPIRE_HOURS", "72"))
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "changeme")
