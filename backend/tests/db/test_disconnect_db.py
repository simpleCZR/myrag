"""客户端断开的落库（需要 PG 的 checkpoint 表）：run_turn 在图跑起来之前被 aclose（routes/chat.py 断开时就这么做），
finally 要把这一轮记成 cancelled、answer 为空、finished_at 有值，且不抛异常（§3.5.6）。"""
from __future__ import annotations

import asyncio
import sys
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine


if sys.platform == 'win32':                # psycopg 异步要 Selector 循环；app.main 在 Windows 上设的是同一个策略
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.models import ChatSession, ToolCall, Trace, Turn
from app.core.db.tenant_ctx import clear_tenant
from app.core.services.agent_chat import run_turn
from app.core.services.chat import start_turn

TENANT = "disconnect-t1"


async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            for model in (Trace, ToolCall, Turn, ChatSession):          # 子表先删；checkpoint 表按 thread_id 天然不撞，不清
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


async def test_disconnect_before_first_node_records_cancelled(env):
    plan = await start_turn(TENANT, user_id=None, session_id=None, query="q")
    stream = run_turn(plan, tenant_id=TENANT, role="readonly", query="q")
    first = await stream.__anext__()
    assert first["event"] == "step" and first["data"]["index"] == 0       # step(0) 在任何节点之前
    await stream.aclose()                                                  # 客户端断开：GeneratorExit 在那个 yield 抛出
    row = (await _rows("select status, stop_reason, answer, finished_at from turns where id = :t", t=plan.turn_id))[0]
    assert (row.status, row.stop_reason, row.answer) == ("cancelled", "cancelled", "")
    assert row.finished_at is not None
