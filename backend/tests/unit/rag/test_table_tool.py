"""table_query 工具层：builtin 包装（租户 / 延迟 import）+ nodes 的 structured 路由 + tool_node 写 table_results。
run_table_query 全程替身，不连库、不碰真模型。"""
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.core.agent import nodes
from app.core.config.settings import Settings, Text2SqlConfig
from app.core.db import tenant_ctx
from app.core.db.models import TurnRoute
from app.core.mcp import builtin, tool_registry
from app.core.rag.tables import query as q
from app.core.rag.tables.query import TableText

MSG = "| price |\n|---|\n| 1 |\n"
TABLE = {"columns": ["price"], "rows": [["1"]], "sql": "select price from orders limit 200", "tables": ["orders"], "prompt_ver": "1"}


def _settings(enabled: bool):
    return lambda: Settings(text2sql=Text2SqlConfig(enabled=enabled))


def _async(value):
    async def _f(*a, **k):
        return value
    return _f


@pytest.fixture
def rq(monkeypatch):
    """替身 run_table_query：记录 (question, table_name, tenant_id)，回固定 TableText。builtin 内是延迟 import，补丁对模块属性生效。"""
    record: list = []

    async def _f(question, table_name, tenant_id):
        record.append((question, table_name, tenant_id))
        return TableText(MSG, dict(TABLE))
    monkeypatch.setattr(q, "run_table_query", _f)
    return record


# ───────── builtin.table_query ─────────
async def test_no_tenant_short_circuits(rq, monkeypatch):
    monkeypatch.setattr(builtin, "get_settings", _settings(True))
    tenant_ctx.clear_tenant()
    assert await builtin.table_query("q") == builtin.NO_TENANT_MSG and not rq


async def test_passes_tenant_and_args(rq, monkeypatch):
    monkeypatch.setattr(builtin, "get_settings", _settings(True))
    tenant_ctx.set_tenant("t7")
    try:
        out = await builtin.table_query("单价", "orders")
    finally:
        tenant_ctx.clear_tenant()
    assert rq == [("单价", "orders", "t7")] and isinstance(out, TableText) and out == MSG


async def test_disabled_returns_text_before_registry(monkeypatch):
    monkeypatch.setattr(builtin, "get_settings", _settings(False))
    monkeypatch.setattr(q, "get_settings", _settings(False))   # 链路读的是 query 自己的 get_settings——由测试定，不由 profile 定
    monkeypatch.setattr(builtin, "get_settings", _settings(False))
    monkeypatch.setattr(q, "load_registry", _async([]))        # 若被调到会回"没有登记"而不是"未启用"
    tenant_ctx.set_tenant("t1")
    try:
        out = await builtin.table_query("q")
    finally:
        tenant_ctx.clear_tenant()
    assert "未启用" in out


def test_not_registered_when_disabled(monkeypatch):
    monkeypatch.setattr(builtin, "get_settings", _settings(False))
    assert "table_query" not in builtin.register_builtin_tools()


def test_registered_when_enabled(monkeypatch):
    monkeypatch.setattr(builtin, "get_settings", _settings(True))
    assert "table_query" in builtin.register_builtin_tools()
    assert not tool_registry.is_write("table_query")
    assert set(builtin.TableQueryArgs.model_fields) == {"query", "table_name"} and builtin.TableQueryArgs.model_fields["table_name"].default is None


# ───────── nodes ─────────
def test_route_structured_wins():
    assert nodes.STRUCTURED_TOOLS == frozenset({"table_query"})
    assert nodes.route_for(["table_query"]) == TurnRoute.structured
    assert nodes.route_for(["table_query", "knowledge_search"]) == TurnRoute.structured
    assert nodes.route_for(["knowledge_search"]) == TurnRoute.rag


@pytest.fixture
def registered(monkeypatch):
    """tool_node 用例自带登记：不依赖同文件别的用例先跑（单跑一条也要成立）。"""
    if "table_query" not in tool_registry.names():
        monkeypatch.setattr(builtin, "get_settings", _settings(True))
        assert "table_query" in builtin.register_builtin_tools()


def _state(call_id="c1", existing=None):
    return {"tenant_id": "t1",
            "messages": [AIMessage(content="", tool_calls=[{"name": "table_query", "args": {"query": "单价"}, "id": call_id}])],
            "steps": [{"call_id": call_id, "name": "table_query", "args_masked": {"query": "单价"}, "status": "running"}],
            "table_results": list(existing or [])}


def test_lifespan_closes_business_pools_after_main_db():
    """源码顺序约束：dispose_business_engines 在 lifespan 的 finally 里，且排在 dispose_engine 之后。"""
    import inspect
    from app import lifespan
    src = inspect.getsource(lifespan.lifespan)
    i_main, i_biz = src.index("await dispose_engine()"), src.index("dispose_business_engines()")
    assert i_biz > i_main and "finally:" in src[:i_main]


async def test_tool_node_writes_table_results(rq, registered):
    out = await nodes.tool_node(_state(), {})
    t = out["table_results"][0]
    assert t["call_id"] == "c1" and t["rows"] == [["1"]] and t["sql"].startswith("select") and t["tables"] == ["orders"]
    assert out["steps"][0]["status"] == "ok" and out["steps"][0]["result"] == MSG[:400] and out["steps"][0]["error"] is None
    assert isinstance(out["messages"][0], ToolMessage) and out["messages"][0].content == MSG and "citations" not in out
    assert rq == [("单价", None, "t1")]          # 租户由 state 经 _run_tool 设回，工具看得到


async def test_tool_node_appends_and_keeps_existing(rq, registered):
    out = await nodes.tool_node(_state(call_id="c2", existing=[{"call_id": "c0", "rows": []}]), {})
    assert [t["call_id"] for t in out["table_results"]] == ["c0", "c2"]
