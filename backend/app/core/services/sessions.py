"""会话服务（决策 A）：列表 / 详情 / 改名 / 删除。设计文档没有会话 CRUD 规格，范围与规则按决策实现。

可见规则（决策 U′）：本人建的会话；admin 看本租户全部。无主会话（user_id 为空：用户被删后留下）
只有 admin 看得见。查不到和不可见一律 SessionNotFound，路由按 40401 返回，不泄露它是否存在。
删除：锁会话行 → 锁全部轮次 → 有在飞轮次则一个不动 → 快照 {session, turns} 入 recycle → 删。
"""
from __future__ import annotations

import logging
import uuid

from sqlalchemy import and_, delete, false, func, select, true
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import session_scope
from app.core.db.models import ChatSession, Turn, TurnStatus
from app.core.services import recycle

logger = logging.getLogger(__name__)

SESSION_COLUMNS = ("id", "tenant_id", "user_id", "title", "created_at")
TURN_COLUMNS = ("id", "session_id", "seq", "question", "answer", "route", "status", "stop_reason",
                "prompt_ver", "feedback", "finished_at", "created_at", "degraded", "citations")
# waiting_user 也算在飞：那一轮挂着 checkpoint 等人批准（9-3），删会话会把它一起带走
SESSION_IN_FLIGHT = (TurnStatus.running, TurnStatus.waiting_user)


class SessionNotFound(Exception):
    """会话不存在，或在本租户里对当前用户不可见。"""


class SessionInFlight(Exception):
    def __init__(self, turn_ids: list[uuid.UUID]) -> None:
        super().__init__("会话里有正在进行的轮次")
        self.turn_ids = turn_ids


def _visible(me: uuid.UUID | None, is_admin: bool):
    """可见条件：admin 不加限制；否则只看本人的。me 为空（令牌里没有可用用户 id）一条都看不到，
    不能写成 user_id IS NULL——那会把无主会话放出来。"""
    if is_admin:
        return true()
    return ChatSession.user_id == me if me is not None else false()


async def list_sessions(session: AsyncSession, *, me: uuid.UUID | None, is_admin: bool,
                        q: str | None = None, limit: int = 20, offset: int = 0) -> tuple[list, int]:
    """本租户可见的会话，按最近活动倒序：最近一轮的时间，没有轮次用建会话的时间。返回 (行, 总数)，
    每行是 (会话, 最近活动时间, 轮次数)。q 对标题做不区分大小写的子串匹配。"""
    cond = _visible(me, is_admin)
    if q:
        pat = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        cond = and_(cond, ChatSession.title.ilike(f"%{pat}%", escape="\\"))
    total = (await session.execute(select(func.count()).select_from(ChatSession).where(cond))).scalar()
    last = (select(Turn.session_id.label("sid"), func.max(Turn.created_at).label("last_at"),
                   func.count().label("n")).group_by(Turn.session_id).subquery())
    last_expr = func.coalesce(last.c.last_at, ChatSession.created_at)
    stmt = (select(ChatSession, last_expr.label("last_at"), func.coalesce(last.c.n, 0).label("n"))
            .outerjoin(last, last.c.sid == ChatSession.id)
            .where(cond).order_by(last_expr.desc(), ChatSession.id).limit(limit).offset(offset))
    return list((await session.execute(stmt)).all()), int(total)


async def get_session(session: AsyncSession, *, session_id: uuid.UUID, me: uuid.UUID | None,
                     is_admin: bool) -> tuple[ChatSession, list[Turn]]:
    """详情：会话行 + 全部轮次按 seq 升序。不可见抛 SessionNotFound。"""
    s = (await session.execute(
        select(ChatSession).where(ChatSession.id == session_id, _visible(me, is_admin))
    )).scalar_one_or_none()
    if s is None:
        raise SessionNotFound(str(session_id))
    turns = (await session.execute(
        select(Turn).where(Turn.session_id == session_id).order_by(Turn.seq))).scalars().all()
    return s, list(turns)


async def rename_session(session: AsyncSession, *, session_id: uuid.UUID, title: str,
                         me: uuid.UUID | None, is_admin: bool) -> ChatSession:
    """改名：锁行，可见即有权（可见 = 本人或 admin）。"""
    s = (await session.execute(
        select(ChatSession).where(ChatSession.id == session_id, _visible(me, is_admin)).with_for_update()
    )).scalar_one_or_none()
    if s is None:
        raise SessionNotFound(str(session_id))
    s.title = title
    await session.flush()
    return s


async def delete_session(tenant_id: str, session_id: uuid.UUID, *, me: uuid.UUID | None,
                         is_admin: bool, deleted_by: uuid.UUID | None) -> dict:
    """删会话：快照和删行在同一事务。有在飞轮次抛 SessionInFlight，一个不动。
    轮次下的工具调用和会话作用域的记忆由库级 CASCADE 一并删；trace 的 turn_id 置空、trace 保留。"""
    async with session_scope(tenant_id) as session:
        s = (await session.execute(
            select(ChatSession).where(ChatSession.id == session_id, _visible(me, is_admin)).with_for_update()
        )).scalar_one_or_none()
        if s is None:
            raise SessionNotFound(str(session_id))
        turns = (await session.execute(
            select(Turn).where(Turn.session_id == session_id).order_by(Turn.seq).with_for_update()
        )).scalars().all()
        flying = [t.id for t in turns if t.status in SESSION_IN_FLIGHT]
        if flying:
            raise SessionInFlight(flying)
        recycle.add_snapshot(session, source_table="sessions", source_pk=str(session_id),
                             snapshot={"session": recycle.snapshot_row(s, SESSION_COLUMNS),
                                       "turns": [recycle.snapshot_row(t, TURN_COLUMNS) for t in turns]},
                             deleted_by=deleted_by)
        await session.execute(delete(Turn).where(Turn.session_id == session_id)
                              .execution_options(synchronize_session=False))
        await session.execute(delete(ChatSession).where(ChatSession.id == session_id)
                              .execution_options(synchronize_session=False))
        logger.info("session deleted: session_id=%s turns=%d", session_id, len(turns))
        return {"session_id": str(session_id), "deleted_turns": len(turns)}
