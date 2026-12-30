"""会话接口（决策 A）：列表、详情、改名、删除。四个接口都要 Bearer。

- 列表和详情：任何已登录角色，包括 readonly。可见范围：本人的会话；admin 看本租户全部，
  无主会话只有 admin 可见。
- 改名和删除：admin / member，且是本人或 admin（可见即有权，看不到的按 40401 返回，不泄露它是否存在）。
- 删除：快照入回收站。有在飞轮次返回 40901，一个不动。
"""
from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from app.api.deps import get_principal, require_roles, user_uuid
from app.api.errors import ApiError, ApiResponse
from app.api.security import Principal
from app.core.config.constants import ErrorCode
from app.core.db import session_scope
from app.core.db.models import ChatSession, Turn
from app.core.services import sessions as sessions_service

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])

MAX_TITLE = 100


class SessionSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime      # 最近一轮的时间；没有轮次等于 created_at
    turn_count: int


class TurnItem(BaseModel):
    id: str
    seq: int
    question: str
    answer: str
    route: str | None = None
    status: str
    stop_reason: str | None = None
    created_at: datetime
    finished_at: datetime | None = None


class SessionDetail(SessionSummary):
    user_id: str | None = None
    turns: list[TurnItem]


class RenameIn(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_TITLE)


def _summary(s: ChatSession, last_at: datetime, turn_count: int) -> dict:
    return SessionSummary(id=str(s.id), title=s.title, created_at=s.created_at,
                         updated_at=last_at, turn_count=turn_count).model_dump(mode="json")


def _turn(t: Turn) -> dict:
    return TurnItem(id=str(t.id), seq=t.seq, question=t.question, answer=t.answer,
                    route=t.route.value if t.route else None, status=t.status.value,
                    stop_reason=t.stop_reason.value if t.stop_reason else None,
                    created_at=t.created_at, finished_at=t.finished_at).model_dump(mode="json")


def _me(principal: Principal) -> tuple[uuid.UUID | None, bool]:
    return user_uuid(principal), principal.role == "admin"


@router.get("", response_model=ApiResponse)
async def list_sessions(q: str | None = Query(None, max_length=100),
                        page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100),
                        principal: Principal = Depends(get_principal)) -> ApiResponse:
    me, is_admin = _me(principal)
    async with session_scope(principal.tenant_id) as session:
        rows, total = await sessions_service.list_sessions(
            session, me=me, is_admin=is_admin, q=q.strip() if q else None,
            limit=page_size, offset=(page - 1) * page_size)
    return ApiResponse(data={"items": [_summary(s, last_at, n) for s, last_at, n in rows],
                             "total": total, "page": page, "page_size": page_size})


@router.get("/{session_id}", response_model=ApiResponse)
async def get_session(session_id: uuid.UUID, principal: Principal = Depends(get_principal)) -> ApiResponse:
    me, is_admin = _me(principal)
    try:
        async with session_scope(principal.tenant_id) as session:
            s, turns = await sessions_service.get_session(session, session_id=session_id, me=me, is_admin=is_admin)
    except sessions_service.SessionNotFound:
        raise ApiError(ErrorCode.NOT_FOUND, f"会话不存在: {session_id}")
    last_at = max((t.created_at for t in turns), default=s.created_at)
    return ApiResponse(data={**_summary(s, last_at, len(turns)),
                              "user_id": str(s.user_id) if s.user_id else None,
                              "turns": [_turn(t) for t in turns]})


@router.patch("/{session_id}", response_model=ApiResponse)
async def rename_session(session_id: uuid.UUID, body: RenameIn,
                         principal: Principal = Depends(require_roles("admin", "member"))) -> ApiResponse:
    title = body.title.strip()
    if not title:
        raise ApiError(ErrorCode.BAD_PARAM, "会话标题不能为空", data={"field": "title"})
    me, is_admin = _me(principal)
    try:
        async with session_scope(principal.tenant_id) as session:
            s = await sessions_service.rename_session(session, session_id=session_id, title=title,
                                                      me=me, is_admin=is_admin)
    except sessions_service.SessionNotFound:
        raise ApiError(ErrorCode.NOT_FOUND, f"会话不存在: {session_id}")
    return ApiResponse(data={"id": str(s.id), "title": s.title})


@router.delete("/{session_id}", response_model=ApiResponse)
async def delete_session(session_id: uuid.UUID,
                         principal: Principal = Depends(require_roles("admin", "member"))) -> ApiResponse:
    me, is_admin = _me(principal)
    try:
        result = await sessions_service.delete_session(principal.tenant_id, session_id, me=me, is_admin=is_admin,
                                                     deleted_by=user_uuid(principal))
    except sessions_service.SessionNotFound:
        raise ApiError(ErrorCode.NOT_FOUND, f"会话不存在: {session_id}")
    except sessions_service.SessionInFlight as e:
        raise ApiError(ErrorCode.DUPLICATE_CONTENT, "会话里有正在进行的轮次，结束后再删除",
                       data={"turn_ids": [str(i) for i in e.turn_ids]})
    return ApiResponse(data=result)
