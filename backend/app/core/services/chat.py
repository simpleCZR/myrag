"""聊天服务：开轮（§3.2 / §3.5.7）。RAG 直答路径已退役（决策 A，3d-5）：检索走 Agent 的 knowledge_search 工具。
start_turn 建会话、取历史、占一轮号——/chat 与 /approve 共用。
错误约定：开轮阶段的业务拒绝抛 ChatError（路由转成统一错误包）；流开始以后的故障一律发 SSE 事件，
因为那时响应头已经发出，再抛异常前端只会看到半截流。"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from dataclasses import dataclass

from sqlalchemy import func, select, update

from app.core.config.constants import ErrorCode
from app.core.db.models import TurnRoute
from app.core.db import session_scope
from app.core.db.models import ChatSession, Turn, TurnStatus

from app.core.rag.retriever.fts import PGFtsSearch

logger = logging.getLogger(__name__)

HISTORY_TURNS = 5                          # 进提示词的历史轮数


class ChatError(Exception):
    """开轮阶段的业务拒绝：带错误码，路由转成统一错误包。"""

    def __init__(self, code: int, message: str, *, data: dict | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


@dataclass(frozen=True)
class TurnPlan:
    turn_id: uuid.UUID
    session_id: uuid.UUID
    trace_id: str
    history: tuple[tuple[str, str], ...]


async def start_turn(tenant_id: str, *, user_id: uuid.UUID | None, session_id: uuid.UUID | None,
                     query: str, is_admin: bool = False) -> TurnPlan:
    """开一轮：没给 session_id 就建会话（标题取问题前 50 字）；取最近几轮历史；写一条 answer 为空的 turn。
    续聊只限本人的会话（admin 不限，无主会话也只有 admin 能续）：否则 40401，和不存在同码。"""

    async with session_scope(tenant_id) as session:
        if session_id is None:
            chat_session = ChatSession(user_id=user_id, title=query[:50])
            session.add(chat_session)
            await session.flush()
        else:
            chat_session = (await session.execute(
                select(ChatSession).where(ChatSession.id == session_id).with_for_update())).scalars().first()
            if chat_session is None:              # RLS：别的租户的会话查不到，按不存在返回
                raise ChatError(ErrorCode.NOT_FOUND, f"会话不存在: {session_id}")
            # 决策 U′：只有限本人或 admin 能续聊；无主会话只有 admin 能续。和不存在同码，不泄露
            if (chat_session.user_id is None or chat_session.user_id != user_id) and not is_admin:
                raise ChatError(ErrorCode.NOT_FOUND, f"会话不存在: {session_id}")
        # 会话行加着锁，同一会话并发提问时轮次号不会撞 UNIQUE(session_id, seq)
        seq = (await session.execute(
            select(func.coalesce(func.max(Turn.seq), 0))
            .where(Turn.session_id == chat_session.id))).scalar() + 1
        rows = (await session.execute(
            select(Turn.question, Turn.answer).where(Turn.session_id == chat_session.id)
            .order_by(Turn.seq.desc()).limit(HISTORY_TURNS))).all()
        turn = Turn(session_id=chat_session.id, seq=seq, question=query, answer="",
                    route=TurnRoute.rag)
        session.add(turn)
        await session.flush()
        history = tuple((q, a or "") for q, a in reversed(rows))
        return TurnPlan(turn.id, chat_session.id, uuid.uuid4().hex, history)


async def set_turn_feedback(tenant_id: str, turn_id: uuid.UUID, *, rating: str,
                            comment: str | None = None, user_id: uuid.UUID | None = None) -> dict:
    """点赞/点踩（10-1 ⑥b）：这一轮必须属于本租户（RLS 查不到按不存在，40401）且已结束（进行中 40001）。
    整体覆盖写 turns.feedback = {rating, comment, user_id, at}：重复提交 = 幂等，最后一次为准。
    不记 audit_logs：这是用户对答案的评价数据，不是审批那样的人工决策。"""
    async with session_scope(tenant_id) as session:
        row = (await session.execute(select(Turn.status).where(Turn.id == turn_id))).first()
        if row is None:
            raise ChatError(ErrorCode.NOT_FOUND, f"轮次不存在: {turn_id}")
        if row.status == TurnStatus.running:
            raise ChatError(ErrorCode.BAD_PARAM, "该轮尚未结束，不能评价")
        fb = {"rating": rating, "comment": comment, "user_id": str(user_id) if user_id else None,
              "at": datetime.now(timezone.utc).isoformat()}
        await session.execute(update(Turn).where(Turn.id == turn_id).values(feedback=fb))
        return fb
