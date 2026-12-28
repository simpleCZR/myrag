"""Agent 落库（需要 PG 运行）：start_turn 造前置行，直接调 persist_turn，不经 HTTP、不经图。
守四件事：收尾写全、挂起不写结束、重放不撞 uq(turn_id, seq)、异常进 degraded。"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.agent.persist import persist_turn
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.models import ChatSession, ToolCall, Trace, Turn
from app.core.db.tenant_ctx import clear_tenant
from app.core.services.chat import start_turn

TENANT = "agent-persist-t1"
STEPS = [{"call_id": "c1", "name": "knowledge_search", "args_masked": {"query": "q"}, "status": "ok", "result": "命中:q"},
         {"call_id": "c2", "name": "boom", "args_masked": {}, "status": "failed", "error": "ValueError: bad"}]


async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            for model in (Trace, ToolCall, Turn, ChatSession):      # 子表先删；表名取 ORM，不手写
                await conn.execute(text(f"delete from {model.__tablename__} where tenant_id = :t"), {"t": TENANT})
    finally:
        await engine.dispose()


@pytest.fixture
async def env():
    await _cleanup()
    init_engine()
    try:
        yield
    finally:
        clear_tenant()
        await dispose_engine()
        await _cleanup()


async def _rows(sql: str, **params):
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(sql), params)).all()
    finally:
        await engine.dispose()


def _state(plan, **override) -> dict:
    base = {"turn_id": str(plan.turn_id), "session_id": str(plan.session_id), "trace_id": plan.trace_id,
            "tenant_id": TENANT, "query": "q", "prompt_ver": "1",
            "messages": [HumanMessage(content="q"), AIMessage(content="草稿")],   # 答案 = 最后一条 AIMessage
            "steps": [dict(s) for s in STEPS], "stop_reason": "final", "route": "rag",
            "citations": [{"chunk_id": "x"}], "degraded_flags": [], "token_in": 10, "token_out": 5}
    return {**base, **override}


async def test_completed_turn_writes_turn_rows_and_span(env):
    plan = await start_turn(TENANT, user_id=None, session_id=None, query="q")
    await persist_turn(TENANT, _state(plan), spans=[("agent", {"token_in": 10, "steps": 2})])
    row = (await _rows("select status, stop_reason, answer, route, prompt_ver, finished_at, degraded, citations "
                       "from turns where id = :t", t=plan.turn_id))[0]
    assert (row.status, row.stop_reason, row.answer, row.route, row.prompt_ver) == ("completed", "final", "草稿", "rag", "1")
    assert row.finished_at is not None and row.degraded == {"items": []} and row.citations == [{"chunk_id": "x"}]
    calls = await _rows(f"select seq, tool_name, status, args, result, error_msg, finished_at "
                        f"from {ToolCall.__tablename__} where turn_id = :t order by seq", t=plan.turn_id)
    assert [(c.seq, c.tool_name, c.status) for c in calls] == [(1, "knowledge_search", "ok"), (2, "boom", "failed")]
    assert calls[0].args == {"query": "q"} and calls[0].result == {"text": "命中:q"} and calls[0].error_msg == ""
    assert calls[1].result is None and calls[1].error_msg == "ValueError: bad" and calls[1].finished_at is not None
    spans = await _rows("select span_name, span_data from traces where turn_id = :t", t=plan.turn_id)
    assert [(s.span_name, s.span_data) for s in spans] == [("agent", {"token_in": 10, "steps": 2})]


async def test_interrupted_turn_stays_waiting_without_answer(env):
    plan = await start_turn(TENANT, user_id=None, session_id=None, query="q")
    running = [{"call_id": "c9", "name": "danger", "args_masked": {"target": "x"}, "status": "running"}]
    await persist_turn(TENANT, _state(plan, stop_reason="interrupted", steps=running))
    row = (await _rows("select status, stop_reason, answer, finished_at from turns where id = :t", t=plan.turn_id))[0]
    assert (row.status, row.stop_reason, row.answer, row.finished_at) == ("waiting_user", "interrupted", "", None)
    calls = await _rows(f"select status, finished_at from {ToolCall.__tablename__} where turn_id = :t", t=plan.turn_id)
    assert [(c.status, c.finished_at) for c in calls] == [("running", None)]


async def test_replay_rewrites_tool_calls_and_error_goes_to_degraded(env):
    plan = await start_turn(TENANT, user_id=None, session_id=None, query="q")
    await persist_turn(TENANT, _state(plan))                                    # 第一次：两步
    await persist_turn(TENANT, _state(plan, steps=STEPS[:1], stop_reason="failed", route="agent"),
                       error="boom: x")                                         # 重放：一步 + 异常，不撞 uq(turn_id, seq)
    calls = await _rows(f"select seq, tool_name, status from {ToolCall.__tablename__} where turn_id = :t", t=plan.turn_id)
    assert [(c.seq, c.tool_name, c.status) for c in calls] == [(1, "knowledge_search", "ok")]
    row = (await _rows("select status, stop_reason, route, degraded from turns where id = :t", t=plan.turn_id))[0]
    assert (row.status, row.stop_reason, row.route) == ("failed", "failed", "agent")
    assert row.degraded == {"items": ["turn_failed: boom: x"]}
