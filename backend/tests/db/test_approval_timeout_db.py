"""审批超时按拒绝的真库部分（需要 PG）：scan_expired 的跨租户 SELECT 只挑「waiting_user 且挂起那一步 started_at 到期」；
begin_approval 对晚到的批准按超时拒绝、人工拒绝照常，批准与拒绝都先翻 running（§3.6）。不走 HTTP，直接调服务层。"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.constants import ErrorCode
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine, session_scope
from app.core.db.models import AuditLog, ChatSession, ToolCall, ToolCallStatus, Turn, TurnStatus
from app.core.services import agent_chat, approval_timeout
from app.core.services.chat import ChatError

TENANT = "hitl-t1"
OLD = datetime.now(timezone.utc) - timedelta(minutes=10)     # 远超 hitl.timeout_seconds(300)


async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            for table in ("traces", "audit_logs", "turns", "sessions"):   # tool_calls 随 turns 级联
                await conn.execute(text(f"delete from {table} where tenant_id = :t"), {"t": TENANT})
    finally:
        await engine.dispose()


async def _seed(*, status: TurnStatus, step_started: datetime | None) -> uuid.UUID:
    """一个会话 + 一轮；step_started 给了就带一个 running 的工具调用步。租户显式给，不依赖请求上下文。"""
    async with session_scope(TENANT) as session:
        s = ChatSession(tenant_id=TENANT, user_id=None, title="t")
        session.add(s)
        await session.flush()
        t = Turn(tenant_id=TENANT, session_id=s.id, seq=1, question="q", answer="", status=status)
        session.add(t)
        await session.flush()
        if step_started is not None:
            session.add(ToolCall(tenant_id=TENANT, turn_id=t.id, seq=1, tool_name="danger", args={"target": "x"},
                                status=ToolCallStatus.running, started_at=step_started))
        return t.id


async def _status(turn_id) -> TurnStatus:
    async with session_scope(TENANT) as session:
        return (await session.execute(select(Turn.status).where(Turn.id == turn_id))).scalar_one()


async def _audits(turn_id) -> list[AuditLog]:
    async with session_scope(TENANT) as session:
        return list((await session.execute(
            select(AuditLog).where(AuditLog.target == str(turn_id)).order_by(AuditLog.id))).scalars().all())


@pytest.fixture
async def db():
    await _cleanup()
    init_engine()
    try:
        yield
    finally:
        await _cleanup()
        await dispose_engine()


async def test_scan_expired_picks_only_old_waiting(db):
    old_waiting = await _seed(status=TurnStatus.waiting_user, step_started=OLD)
    await _seed(status=TurnStatus.waiting_user, step_started=datetime.now(timezone.utc))   # 刚挂起：不挑
    await _seed(status=TurnStatus.completed, step_started=OLD)                               # 已结束，残留 running 步也不算
    await _seed(status=TurnStatus.waiting_user, step_started=None)                           # 没有 running 步：fail open，不挑
    found = await approval_timeout.scan_expired()
    assert [(t.tenant_id, t.turn_id, t.role) for t in found] == [(TENANT, old_waiting, "readonly")]   # 用户为空 -> readonly


async def test_late_approve_rejected_but_deny_allowed(db):
    turn_id = await _seed(status=TurnStatus.waiting_user, step_started=OLD)
    with pytest.raises(ChatError) as e:
        await agent_chat.begin_approval(TENANT, turn_id, user_id=None, is_admin=True, approve=True)
    assert e.value.code == ErrorCode.NOT_AWAITING_APPROVAL
    assert await _status(turn_id) == TurnStatus.waiting_user and await _audits(turn_id) == []   # 拒在翻 running 之前，不记审计
    plan = await agent_chat.begin_approval(TENANT, turn_id, user_id=None, is_admin=True, approve=False, comment="太久了")
    assert plan.turn_id == turn_id and await _status(turn_id) == TurnStatus.running
    assert [(a.action, a.detail["comment"], a.user_id) for a in await _audits(turn_id)] == [("deny", "太久了", None)]


async def test_fresh_approve_flips_running(db):
    turn_id = await _seed(status=TurnStatus.waiting_user, step_started=datetime.now(timezone.utc))
    plan = await agent_chat.begin_approval(TENANT, turn_id, user_id=None, is_admin=True, approve=True, comment="可以")
    assert plan.turn_id == turn_id and await _status(turn_id) == TurnStatus.running
    assert [a.action for a in await _audits(turn_id)] == ["approve"]
