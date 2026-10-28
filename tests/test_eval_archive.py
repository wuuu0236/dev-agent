"""评估环节的回归测试：存档读取、按库过滤、路径安全、依赖前置检查。

这组测试**不需要 Milvus、不需要 API key**：
  · 存档读取只用仓库里已有的 data/eval_history/*.json；
  · 依赖检查用 monkeypatch 替换 ensure_ready，不真连服务；
  · 「跑评估」的用例都在 preflight 就返回，不会真的调 LLM。

对应这次修的四个问题（2026-10-28）：
  1. Milvus 没起时跑评估会产出全 0 的假结果 —— 现在前置拦住并返回可读提示；
  2. 配置对比在某组失败时会落一份 metrics 全空的存档 —— 现在中止且不落盘；
  3. 存档列表不分知识库，换个库看到的还是上一个库的数字 —— 现在支持 kb_id 过滤；
  4. /api/eval/history/{filename} 的 filename 直接拼路径 —— 现在只接受纯文件名。
"""
import pytest

from src import evaluation_ragas as er


# ================================================================
# 检索层评测存档（retrieval_eval_*.json）
# ================================================================

def test_list_retrieval_history_exposes_panel_fields():
    """面板要显示的字段必须都有，且是 0-1 的小数（前端自己 ×100）。

    K 跟着存档自己的 top_k 走，不是写死 5 —— 这条断言就是防止以后有人
    把 `Recall@5` 硬编码回去。
    """
    items = er.list_retrieval_history()
    if not items:
        pytest.skip("仓库里没有检索层评测存档")

    first = items[0]
    for key in ("file", "timestamp", "kb_id", "top_k", "cases_total",
                "recall", "hit", "hit1", "mrr"):
        assert key in first, f"缺少面板字段: {key}"

    assert first["file"].startswith(er.RETRIEVAL_ARCHIVE_PREFIX)

    k = first["top_k"]
    archive = er.load_retrieval_history(first["file"])
    assert first["recall"] == archive["summary"][f"Recall@{k}"]
    assert first["mrr"] == archive["summary"]["MRR"]


def test_list_retrieval_history_filters_by_kb():
    items = er.list_retrieval_history()
    kb_ids = {i["kb_id"] for i in items}
    if len(kb_ids) < 2:
        pytest.skip("存档只覆盖一个知识库，无法验证过滤")

    target = sorted(kb_ids)[0]
    only = er.list_retrieval_history(target)
    assert only
    assert all(i["kb_id"] == target for i in only)
    assert len(only) < len(items), "过滤后应当少于全部"


def test_list_retrieval_history_sorted_newest_first():
    ts = [i["timestamp"] for i in er.list_retrieval_history()]
    assert ts == sorted(ts, reverse=True)


def test_load_retrieval_history_roundtrip():
    items = er.list_retrieval_history()
    if not items:
        pytest.skip("仓库里没有检索层评测存档")

    data = er.load_retrieval_history(items[0]["file"])
    assert data is not None
    assert "summary" in data and "details" in data
    assert data["details"], "details 应当包含逐题结果"


def test_load_retrieval_history_rejects_ragas_file():
    """两类存档不能串：拿 RAGAS 的文件名去读检索层，必须返回 None。"""
    ragas = er.list_history()
    if not ragas:
        pytest.skip("仓库里没有 RAGAS 存档")
    assert er.load_retrieval_history(ragas[0]["file"]) is None


# ================================================================
# RAGAS 存档（eval_*.json）按库过滤
# ================================================================

def test_list_history_filters_by_kb():
    all_items = er.list_history()
    kb_ids = {i["kb_id"] for i in all_items}
    if len(kb_ids) < 2:
        pytest.skip("RAGAS 存档只覆盖一个知识库，无法验证过滤")

    target = sorted(kb_ids)[0]
    only = er.list_history(target)
    assert only
    assert all(i["kb_id"] == target for i in only)
    assert len(only) < len(all_items)


def test_list_history_without_filter_returns_all():
    assert len(er.list_history()) == len(er.list_history(None))


# ================================================================
# 路径安全：filename 来自 URL，不能越界
# ================================================================

@pytest.mark.parametrize("bad", [
    "../.env",
    "../../requirements.txt",
    "sub/eval_x.json",
    "..\\..\\.env",
    "eval_history.json.txt",
    "",
    None,
])
def test_archive_path_rejects_escape(bad):
    assert er._safe_archive_path(bad) is None
    assert er.load_history(bad) is None
    assert er.load_retrieval_history(bad) is None


def test_archive_path_accepts_real_file():
    items = er.list_history()
    if not items:
        pytest.skip("仓库里没有 RAGAS 存档")
    assert er._safe_archive_path(items[0]["file"]) is not None


# ================================================================
# 依赖前置检查：向量库不可达时不许跑出假结果
# ================================================================

def test_preflight_reports_unreachable(monkeypatch):
    import src.vector_store as vs

    monkeypatch.setattr(vs, "ensure_ready", lambda: (False, "连不上向量库服务（测试）"))
    assert er._preflight() == "连不上向量库服务（测试）"


def test_preflight_passes_when_ready(monkeypatch):
    import src.vector_store as vs

    monkeypatch.setattr(vs, "ensure_ready", lambda: (True, ""))
    assert er._preflight() is None


def test_preflight_swallows_unexpected_exception(monkeypatch):
    """ensure_ready 自己炸了，也要变成一句可读提示，而不是把 traceback 抛给面板。"""
    import src.vector_store as vs

    def boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(vs, "ensure_ready", boom)
    msg = er._preflight()
    assert msg and "向量库检查失败" in msg


def test_run_ragas_eval_stops_when_vector_store_down(monkeypatch):
    """这条是核心：不能返回一份"跑完了但全 0"的结果。"""
    import src.vector_store as vs

    monkeypatch.setattr(vs, "ensure_ready", lambda: (False, "请先启动 Milvus"))
    res = er.run_ragas_eval("kb_x", [{"question": "q", "reference": "r"}])

    assert res == {"error": "请先启动 Milvus"}
    assert "metrics" not in res


def test_compare_configs_stops_when_vector_store_down(monkeypatch):
    import src.vector_store as vs

    monkeypatch.setattr(vs, "ensure_ready", lambda: (False, "请先启动 Milvus"))
    res = er.compare_configs(
        "kb_x", [{"question": "q", "reference": "r"}],
        [{"name": "top_k=3", "top_k": 3}],
    )

    assert "error" in res
    assert "results" not in res


def test_compare_configs_aborts_without_saving_on_failure(monkeypatch):
    """某组配置跑挂了就整体中止，且**不落存档**——否则历史里多一份全空的记录。"""
    import src.vector_store as vs

    monkeypatch.setattr(vs, "ensure_ready", lambda: (True, ""))
    monkeypatch.setattr(er, "run_ragas_eval", lambda *a, **kw: {"error": "boom"})
    monkeypatch.setattr(er, "save_result", lambda r: pytest.fail("失败时不应写入存档"))

    res = er.compare_configs(
        "kb_x", [{"question": "q", "reference": "r"}],
        [{"name": "top_k=3", "top_k": 3}],
    )

    assert "error" in res and "boom" in res["error"]


# ================================================================
# 均值必须忽略 NaN（2026-10-28 补跑时踩到的真 bug）
# ================================================================

def test_mean_percent_ignores_nan():
    """一道题超时不该把整批均分打成 0。

    实测场景：逐题 100 / 80.6 / 95 都是高分，但其中混了 NaN，
    旧实现 `sum(col)/len(col)` 直接变 NaN → _to_percent → 0.0，
    面板上看起来像"检索完全失效"。
    """
    nan = float("nan")
    assert er._mean_percent([1.0, 0.5]) == 75.0
    assert er._mean_percent([1.0, nan]) == 100.0, "NaN 应被跳过，而不是把结果拉成 0"
    assert er._mean_percent([nan, 0.8, nan, 0.4]) == 60.0
    # 全部没算出来时才给 0
    assert er._mean_percent([nan, nan]) == 0.0
    assert er._mean_percent([]) == 0.0


def test_as_float_handles_bad_values():
    nan = float("nan")
    assert er._as_float(0.5) == 0.5
    assert er._as_float("0.25") == 0.25
    assert er._as_float(nan) is None
    assert er._as_float(None) is None
    assert er._as_float("abc") is None
