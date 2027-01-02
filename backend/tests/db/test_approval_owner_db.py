"""审批所有权的真库部分（需要 PG）：非 admin 只能批准自己创建的会话里的轮次；会话没有所有者
（删用户后 sessions.user_id 被 SET NULL）时只有 admin 能批。40401 在翻 running / 写 audit_logs 之前返回：
轮次状态不变、审计零写入。不走 HTTP，直接调服务层；与 test_approval_timeout_db.py 同一套库与 fixture 模式。"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import insert, func, select, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.constants import ErrorCode
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine, session_scope
from app.core.db.models import AuditLog, ChatSession, Turn, TurnStatus, User
from app.core.services import agent_chat
from app.core.services.chat import ChatError

TENANT = "hitl-own-t1"


async def _cleanup() -> None:
    """迁移角色绕过 RLS，只清本租户；顺序与外键一致（tool_calls 随 turns 级联）。"""
    engine = create_async_engine(get_settings().database.migration_url)
    async with engine.connect() as conn:
        for table in ("traces", "audit_logs", "turns", "sessions"):
            await conn.execute(text(f"delete from {table} where tenant_id = :t"), {"t": TENANT})
        await conn.execute(
            text("delete from users where tenant_id = :t and username like 'hitl-own-%'"),
            {"t": TENANT},
        )
        await conn.commit()
    await engine.dispose()


async def _new_user() -> uuid.UUID:
    """在测试租户里造第二个身份（users 只有一行，且 audit_logs.user_id 有外键）：
    迁移角色绕过 RLS 插入 username 带 hitl-own- 前缀的临时用户，password_hash 是不可登录的占位串；
    _cleanup 按租户 + 前缀删除；绝不触碰真实用户。"""
    engine = create_async_engine(get_settings().database.migration_url)
    user_id = uuid.uuid4()
    try:
        async with engine.begin() as conn:
            await conn.execute(
                insert(User).values(
                    id=user_id,
                    tenant_id=TENANT,
                    username=f"hitl-own-{uuid.uuid4().hex[:12]}",
                    password_hash="!disabled",
                    role="member",
                ),
            )
    finally:
        await engine.dispose()
    return user_id


async def _any_user(exclude: uuid.UUID | None = None) -> uuid.UUID | None:
    """只读取一个现有用户的 id 当会话所有者（sessions.user_id 有外键）；不新建、不修改 users。exclude 用于排除某用户（需要第二个身份时用）。"""
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.connect() as conn:
            query = select(User.id)
            if exclude is not None:
                query = query.where(User.id != exclude)
            return await conn.scalar(query.order_by(User.id).limit(1))
    finally:
        await engine.dispose()


async def _seed(status: TurnStatus, owner: uuid.UUID | None) -> uuid.UUID:
    async with session_scope(TENANT) as session:
        chat_session = ChatSession(tenant_id=TENANT, user_id=owner, title="own")
        session.add(chat_session)
        await session.flush()
        turn = Turn(session_id=chat_session.id, seq=1, question="q", answer="", status=status)
        session.add(turn)
        await session.commit()
        return turn.id


async def _status(turn_id: uuid.UUID) -> TurnStatus:
    async with session_scope(TENANT) as session:
        return (await session.execute(select(Turn.status).where(Turn.id == turn_id))).scalar_one()


async def _audits(turn_id: uuid.UUID) -> list[str]:
    async with session_scope(TENANT) as session:
        rows = await session.execute(
            select(AuditLog.action).where(AuditLog.target == str(turn_id)).order_by(AuditLog.id)
        )
        return [a for (a,) in rows.all()]


async def _audit_count() -> int:
    async with session_scope(TENANT) as session:
        return (await session.execute(
            select(func.count()).select_from(AuditLog).where(AuditLog.tenant_id == TENANT)
        )).scalar_one()


@pytest.fixture
async def db():
    await _cleanup()
    init_engine()
    yield
    await _cleanup()
    await dispose_engine()


async def test_member_cannot_approve_others_session(db):
    owner = await _any_user()
    if owner is None:
        pytest.skip("users 表为空，没有可用的会话所有者")
    turn_id = await _seed(TurnStatus.waiting_user, owner=owner)
    other = await _new_user()
    before = await _audit_count()
    with pytest.raises(ChatError) as ei:
        await agent_chat.begin_approval(TENANT, turn_id, user_id=other, approve=True)
    assert ei.value.code == ErrorCode.NOT_FOUND
    assert await _status(turn_id) == TurnStatus.waiting_user  # 40401 挡在翻 running 之前
    assert await _audits(turn_id) == []
    assert await _audit_count() == before


async def test_owner_member_can_approve_own_session(db):
    owner = await _any_user()
    if owner is None:
        pytest.skip("users 表为空，没有可用的会话所有者")
    turn_id = await _seed(TurnStatus.waiting_user, owner=owner)
    await agent_chat.begin_approval(TENANT, turn_id, user_id=owner, approve=True)
    assert await _status(turn_id) == TurnStatus.running
    assert await _audits(turn_id) == ["approve"]


async def test_admin_can_approve_others_session(db):
    owner = await _any_user()
    if owner is None:
        pytest.skip("users 表为空，没有可用的会话所有者")
    admin = await _new_user()
    turn_id = await _seed(TurnStatus.waiting_user, owner=owner)
    await agent_chat.begin_approval(TENANT, turn_id, user_id=admin, approve=True,
                                   is_admin=True, comment="admin 代批")
    assert await _status(turn_id) == TurnStatus.running
    assert await _audits(turn_id) == ["approve"]


async def test_orphan_session_only_admin_can_approve(db):
    turn_id = await _seed(TurnStatus.waiting_user, owner=None)
    with pytest.raises(ChatError) as ei:  # 有身份的 member
        await agent_chat.begin_approval(TENANT, turn_id, user_id=uuid.uuid4(), approve=True)
    assert ei.value.code == ErrorCode.NOT_FOUND
    with pytest.raises(ChatError) as ei:  # 无身份（deps.user_uuid 对非 UUID sub 记 None 的情形）
        await agent_chat.begin_approval(TENANT, turn_id, user_id=None, approve=True)
    assert ei.value.code == ErrorCode.NOT_FOUND
    assert await _status(turn_id) == TurnStatus.waiting_user
    assert await _audits(turn_id) == []
    await agent_chat.begin_approval(TENANT, turn_id, user_id=None, approve=True, is_admin=True)
    assert await _status(turn_id) == TurnStatus.running
    assert await _audits(turn_id) == ["approve"]  # 审计 actor 为 None：现状固化（README 待办 2）


async def test_admin_with_unknown_user_id_is_rejected(db):
#    admin 令牌指向已删除/不存在的 UUID：写审计会撞 audit_logs.user_id 外键 → 曾是 500。
#    修后在翻 running / 写审计之前返回 40101；admin + user_id=None 的路径不受影响（见上一条用例）。
    owner = await _any_user()
    if owner is None:
        pytest.skip("users 表为空，没有可用的会话所有者")
    turn_id = await _seed(TurnStatus.waiting_user, owner=owner)
    before = await _audit_count()
    with pytest.raises(ChatError) as ei:
        await agent_chat.begin_approval(TENANT, turn_id, user_id=uuid.uuid4(), approve=True, is_admin=True)
    assert ei.value.code == ErrorCode.UNAUTHENTICATED
    assert await _status(turn_id) == TurnStatus.waiting_user
    assert await _audits(turn_id) == []
    assert await _audit_count() == before
