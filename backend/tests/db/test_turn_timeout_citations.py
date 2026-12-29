"""墙钟超时轮的引用（需要 PG + 真图，模型 fake）：第一步 knowledge_search 命中 → 第二步模型拖过 turn_timeout →
轮次 forced 收尾时先 degraded(turn_timeout)，再 citation 事件，再 turn_end；turns.citations 与发出的一致。"""
from __future__ import annotations

import asyncio
import sys
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

if sys.platform == "win32":                # psycopg 异步要 Selector 循环；app.main 在 Windows 上设的是同一个策略
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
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

TENANT = "tt-c1"
CHUNK, DOC = uuid.uuid4(), uuid.uuid4()
HIT = {"chunk_id": str(CHUNK), "doc_id": str(DOC), "type": "text", "header_path": "年假", "score": 0.9}
TCS = "tool" + "_calls"        # 这个字面量传输通道会吞，拆开拼

class _FakeSearch(str):
    """冒充 knowledge_search 的返回：真 SearchText 是带 .hits 的 str 子类（_set_step 要切片、ToolMessage 要 str()）。
    hits 的元素是 dict：_merge_citations 用 .get("chunk_id") 去重。"""

    hits = [HIT]

    async def ainvoke(self, args, config):
        return self

    async def ainvoke(self, args, config):
        return self

class _SlowSecondCall:
    """组合而不是继承：ScriptedModel 是 pydantic 模型，实例上加不了非字段属性。
    第二次调用（拿到工具结果后的作答步）先睡 3 秒，越过 1 秒的轮墙钟。"""

    def __init__(self, script):
        self.inner = ScriptedModel(script=script)
        self.calls = 0

    def bind_tools(self, tools):
        return self                                   # agent_node：有工具就 bind；假模型不需要绑

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        if self.calls > 1:
            await asyncio.sleep(3)
        return await self.inner.ainvoke(messages, **kwargs)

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
    for table in cleanup.TABLES:                        # checkpoint 表没有 tenant_id：按 thread_id 前缀删本租户的
        await _sql(f"delete from {table} where thread_id like :p", {"p": f"{TENANT}:%"})

@pytest.fixture
async def env(monkeypatch):
    monkeypatch.setenv("CONFIG_ENV_agent__turn_timeout_seconds", "1")
    get_settings.cache_clear()
    await _cleanup()
    init_engine()
    try:
        yield
    finally:
        clear_tenant()
        await dispose_engine()
        get_settings.cache_clear()                  # 恢复不带 1 秒墙钟的配置
        await _cleanup()

async def test_forced_turn_emits_citations_after_degraded(env, monkeypatch):
    monkeypatch.setattr(registry, "get", lambda name: _FakeSearch("年假申请流程"))   # names()/is_write 不动：走真只读分支
    slow = _SlowSecondCall(script=[{TCS: [{"name": "knowledge_search", "args": {"query": "年假"}}]},
                             {"content": "太晚的回答"}])                     # 只建一次：计数器在同一实例上累加
    monkeypatch.setattr(factory, "get_chat_model", lambda role=None: slow)
    plan = await start_turn(TENANT, user_id=None, session_id=None, query="年假怎么申请")

    events = [e async for e in run_turn(plan, tenant_id=TENANT, role="readonly", query="年假怎么申请")]
    names = [e["event"] for e in events]
    assert names[0] == "step" and names[-1] == "turn_end"
    assert events[-1]["data"]["stop_reason"] == "forced"
    d = names.index("degraded")
    assert events[d]["data"]["reason"] == "turn_timeout"
    assert names[d:] == ["degraded", "citation", "turn_end"]              # 引用在 degraded 之后、turn_end 之前
    assert [e["data"]["chunk_id"] for e in events[d + 1:-1]] == [str(CHUNK)]

    row = (await _sql("select status::text, stop_reason::text, jsonb_array_length(citations),"
                      " degraded->'items' from turns where id = :t", {"t": plan.turn_id}, fetch=True))[0]
    assert tuple(row[:3]) == ("completed", "forced", 1)                   # 落库的引用 = 发出的引用
    assert "turn_timeout" in row[3]
    call = (await _sql("select status::text, finished_at is not null from " + ToolCall.__tablename__
                       + " where turn_id = :t", {"t": plan.turn_id}, fetch=True))[0]
    assert tuple(call) == ("ok", True)                                    # 超时前已完成的那步工具调用是完整的
