"""state 里只放值（§3.5.2 契约：stop_reason / route / steps.status 都是枚举的值）：整轮读写 checkpoint 不该出现
unregistered type 的 warning（严格模式下直接抛）；墙钟打在工具执行中时，进行中的那一步收口成 skipped + 原因，不以 running 落库。"""
from __future__ import annotations

import asyncio
import logging
import sys
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from langgraph.checkpoint.serde import jsonplus
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.models import ChatSession, ToolCall, Trace, Turn
from app.core.db.tenant_ctx import clear_tenant
from app.core.mcp import tool_registry as registry
from app.core.models import factory
from app.core.services import checkpoint_cleanup as cleanup
from app.core.services.agent_chat import run_turn
from app.core.services.chat import start_turn

try:
    from tests.unit.test_agent_nodes import ScriptedModel
except ImportError:
    from test_agent_nodes import ScriptedModel

TENANT = "tt-c2"
TCS = "tool" + "_calls"
QUERY = "年假怎么申请"

class _FakeSearch(str):
    """冒充 knowledge_search 的返回：带 .hits 的 str 子类。delay 是类属性：str 子类不能在 __init__ 里接参数。"""
    hits = [{"chunk_id": str(uuid.uuid4()), "doc_id": str(uuid.uuid4()), "type": "text"}]
    delay = 0.0

    async def ainvoke(self, args, config):
        if self.delay:
            await asyncio.sleep(self.delay)
        return self


class _SlowSearch(_FakeSearch):
    delay = 3.0                                   # 跑过 1 秒墙钟


async def _sql(stmt: str, params: dict | None = None, *, fetch: bool = False):
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            res = await conn.execute(text(stmt), params or {})
            return res.all() if fetch else None
    finally:
        await engine.dispose()

async def _cleanup() -> None:
    for model in (Trace, ToolCall, Turn, ChatSession):
        await _sql(f"delete from {model.__tablename__} where tenant_id = :t", {"t": TENANT})
    for table in cleanup.TABLES:
        await _sql(f"delete from {table} where thread_id like :p", {"p": f"{TENANT}:%"})

@pytest.fixture
async def env(monkeypatch):
    await _cleanup()
    init_engine()
    try:
        yield
    finally:
        clear_tenant()
        await dispose_engine()
        get_settings.cache_clear()                  # 测试里改过的 settings 从这里恢复
        await _cleanup()

def _models(monkeypatch, script) -> None:
    light = ScriptedModel(script=script)
    strong = ScriptedModel(script=[{"content": "答"}])
    monkeypatch.setattr(factory, "get_chat_model", lambda role=None: light if role == "light" else strong)

async def test_state_holds_values_and_checkpoint_has_no_unregistered_types(env, monkeypatch, caplog):
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")                 # 再有枚举漏进 state：反序列化直接抛
    monkeypatch.setattr(jsonplus, "_warned_unregistered_types", set())     # 源码按 (module, name) 进程内去重：清掉，别让前面的测试替它沉默
    monkeypatch.setattr(registry, "get", lambda name: _FakeSearch("年假申请流程"))
    _models(monkeypatch, [{TCS: [{"name": "knowledge_search", "args": {"query": "年假"}}]}, {"content": "草稿"}])
    plan = await start_turn(TENANT, user_id=None, session_id=None, query=QUERY)

    with caplog.at_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus"):
        events = [e async for e in run_turn(plan, tenant_id=TENANT, role="readonly", query=QUERY)]
    assert events[-1]["event"] == "turn_end"
    end = events[-1]["data"]
    assert isinstance(end["stop_reason"], str) and end["stop_reason"] == "final"   # 发给前端的是值
    assert isinstance(end["route"], str) and end["route"] == "rag"
    assert not [r.getMessage() for r in caplog.records if "unregistered" in r.getMessage()]
    row = (await _sql("select route::text, stop_reason::text from turns where id = :t", {"t": plan.turn_id}, fetch=True))[0]
    assert tuple(row) == ("rag", "final")

async def test_wall_clock_during_tool_marks_running_step_skipped(env, monkeypatch):
    monkeypatch.setenv("CONFIG_ENV_agent__turn_timeout_seconds", "1")
    get_settings.cache_clear()
    monkeypatch.setattr(registry, "get", lambda name: _SlowSearch("年假申请流程"))   # 工具跑 3 秒，越过 1 秒墙钟
    _models(monkeypatch, [{TCS: [{"name": "knowledge_search", "args": {"query": "年假"}}]}, {"content": "太晚"}])
    plan = await start_turn(TENANT, user_id=None, session_id=None, query=QUERY)

    events = [e async for e in run_turn(plan, tenant_id=TENANT, role="readonly", query=QUERY)]
    names = [e["event"] for e in events]
    assert events[-1]["data"]["stop_reason"] == "forced" and "citation" not in names   # 工具没跑完：没有引用
    turn = (await _sql("select status::text, stop_reason::text from turns where id = :t", {"t": plan.turn_id}, fetch=True))[0]
    assert tuple(turn) == ("completed", "forced")
    call = (await _sql("select status::text, error_msg, finished_at is not null from " + ToolCall.__tablename__
                       + " where turn_id = :t", {"t": plan.turn_id}, fetch=True))[0]
    assert call[0] == "skipped" and "墙钟" in call[1] and call[2] is True      # 不再是 running / finished_at NULL
