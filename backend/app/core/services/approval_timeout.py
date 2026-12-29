"""审批超时按拒绝（§3.5.5 / §3.6）：定时扫描 waiting_user 的轮次，挂起超过 agent.hitl.timeout_seconds 的
用 Command(resume="timeout") 恢复：approve_node 记 skipped + 超时文本，agent_node 据此继续作答并正常收尾。

- 等待起点 = 挂起那一步 tool_calls.started_at（挂起分支 persist_turn 落库的时刻；running 步 finished_at 为空）。
  不加列、不迁移；要精确到挂起时刻再加 turns.waiting_since，只改这一条 SELECT。
- 扫描跨租户：与 reconcile 同一模式——migration_url 只读、一条固定 SELECT、不接收外部输入（红线 24 的第二个例外）。
- 逐轮处理在该租户的 RLS 会话里：FOR UPDATE 锁行，仍 waiting_user 才动；先翻成 running 再恢复图，
  晚到的人工批准会在 begin_approval 被 40902 挡住；审计写 deny/timeout。恢复流没人看，排空即可，落库在流里完成。
- redis 多副本用 RedisLock 保证同一时刻一个副本在扫；local 单进程不需要。
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db import session_scope
from app.core.db.models import AuditLog, ChatSession, ToolCall, ToolCallStatus, Turn, TurnStatus, User
from app.core.queue.redis import RedisLock
from app.core.services import agent_chat
from app.core.services.chat import TurnPlan

logger = logging.getLogger(__name__)
BATCH = 20                                   # 一轮最多处理多少：每轮一次模型调用，别形成洪峰
FALLBACK_ROLE = "readonly"                   # 用户已删：恢复流里 agent_node 选工具表用


@dataclass(frozen=True)
class ExpiredTurn:
    tenant_id: str
    turn_id: uuid.UUID
    session_id: uuid.UUID
    role: str


def cutoff(timeout: timedelta, now: datetime | None = None) -> datetime:
    """started_at 早于这个时刻就算到期。"""
    return (now or datetime.now(timezone.utc)) - timeout


async def scan_expired(*, timeout: timedelta | None = None, limit: int = BATCH) -> list[ExpiredTurn]:
    """跨租户只读扫描：waiting_user 且挂起那一步 started_at 早于 cutoff。按到期先后排序，最多 limit 条。"""
    url = get_settings().database.migration_url
    if not url:
        raise RuntimeError("审批超时扫描需要 database.migration_url：跨租户读要用不受 RLS 约束的角色")
    if timeout is None:
        timeout = timedelta(seconds=get_settings().agent.hitl.timeout_seconds)
    since = (select(ToolCall.turn_id, func.min(ToolCall.started_at).label("since"))
             .where(ToolCall.status == ToolCallStatus.running)
             .group_by(ToolCall.turn_id).subquery())
    stmt = (select(Turn.tenant_id, Turn.id, Turn.session_id, func.coalesce(User.role, FALLBACK_ROLE))
            .join(since, since.c.turn_id == Turn.id)
            .join(ChatSession, ChatSession.id == Turn.session_id)
            .join(User, User.id == ChatSession.user_id, isouter=True)
            .where(Turn.status == TurnStatus.waiting_user, since.c.since < cutoff(timeout))
            .order_by(since.c.since).limit(limit))
    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
    finally:
        await engine.dispose()
    return [ExpiredTurn(r[0], r[1], r[2], r[3]) for r in rows]


async def expire_one(turn: ExpiredTurn) -> bool:
    """锁行、翻 running、写审计，再用 timeout 恢复图并排空事件流。已被处理（不是 waiting_user）返回 False。"""
    waited = get_settings().agent.hitl.timeout_seconds
    async with session_scope(turn.tenant_id) as session:
        status = (await session.execute(
            select(Turn.status).where(Turn.id == turn.turn_id).with_for_update())).scalar_one_or_none()
        if status != TurnStatus.waiting_user:
            return False
        await session.execute(update(Turn).where(Turn.id == turn.turn_id).values(status=TurnStatus.running))
        session.add(AuditLog(tenant_id=turn.tenant_id, user_id=None, action="deny", target=str(turn.turn_id),
                             detail={"approve": False, "comment": "", "reason": "timeout",
                                     "waited_seconds": waited, "session_id": str(turn.session_id)}))
    plan = TurnPlan(turn.turn_id, turn.session_id, "", ())
    events = agent_chat.run_turn(plan, tenant_id=turn.tenant_id, role=turn.role, query="",
                                 resume=agent_chat.RESUME_TIMEOUT)
    async for _event in events:      # 没人看这条流；落库在 memory_node / run_turn 里完成
        pass
    return True


async def run_once(*, lock: RedisLock | None = None, limit: int = BATCH) -> int:
    """跑一轮：先拿锁，扫描，逐轮处理；单轮失败只记日志。没拿到锁返回 0 且不扫。"""
    if lock is not None and not await lock.acquire():
        logger.info("approval timeout scan skipped: 另一个副本持有锁")
        return 0
    try:
        turns = await scan_expired(limit=limit)
        expired = 0
        for turn in turns:
            try:
                expired += await expire_one(turn)
            except Exception:  # noqa: BLE001 —— 一轮坏不掉整批
                logger.exception("approval timeout: turn=%s 处理失败", turn.turn_id)
        if turns:
            logger.info("approval timeout: found=%d expired=%d", len(turns), expired)
        return expired
    finally:
        if lock is not None:
            await lock.release()


async def approval_timeout_loop(*, interval: float, lock: RedisLock | None = None) -> None:
    """常驻。先睡再跑；被取消即退出。恢复流被取消时那轮按 run_turn 的 finally 记 cancelled。"""
    while True:
        await asyncio.sleep(interval)
        try:
            await run_once(lock=lock)
        except Exception:  # noqa: BLE001 —— 一次失败不能让循环停下
            logger.exception("approval timeout scan failed")
