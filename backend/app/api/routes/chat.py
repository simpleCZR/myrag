"""聊天接口（§3.2）：POST /api/v1/chat，SSE 流式回吐，事件名见 constants.SSEEvent。
流开始前的拒绝走统一错误包；流开始后的故障只发 error 事件，那时响应头已经发出。
事件：token / citation / step / tool_call / tool_result / degraded / error / interrupt / turn_end（§2.4）。
"/chat 的 RAG 直答已退役；/api/v1/chat/agent 保留为别名（决策 A，3d-5）。"""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import get_principal, kb_owned, require_roles, user_uuid
from app.api.errors import ApiError, ApiResponse
from typing import Literal
from app.api.security import Principal
from app.core.config.constants import ErrorCode, SSEEvent
from app.core.config.settings import get_settings
from app.core.models import factory
from app.core.services import agent_chat, chat as chat_service

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

MAX_QUERY = 4000


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY)
    session_id: uuid.UUID | None = None       # 不传：新会话
    kb_id: uuid.UUID | None = None            # 不传：不限定库，模型先 list_knowledge_bases 再选库
    stream: bool = True                       # false：把事件合起来走一次普通响应


def _sse(event: dict) -> bytes:
    data = json.dumps(event["data"], ensure_ascii=False)
    return f"event: {event['event']}\ndata: {data}\n\n".encode("utf-8")




def _merged(events: list[dict]) -> dict:
    """非流式：token 合成 answer；过程事件原样进 process；挂起时单列 interrupt（那时没有 turn_end）。"""
    data: dict = {"answer": "", "citations": [], "degraded": [], "process": []}
    for event in events:
        name, body = event["event"], event["data"]
        if name == SSEEvent.TOKEN:
            data["answer"] += body["text"]
        elif name == SSEEvent.CITATION:
            data["citations"].append(body)
        elif name == SSEEvent.DEGRADED:
            data["degraded"].append(body)
        elif name == SSEEvent.INTERRUPT:
            data["interrupt"] = body
        elif name == SSEEvent.TURN_END:
            data.update(body)
        else:
            data["process"].append(event)
    return data

def _stream(events) -> StreamingResponse:
    async def stream() -> AsyncIterator[bytes]:
        async for event in events:
            yield _sse(event)
    return StreamingResponse(stream(), media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@router.post("")
@router.post("/agent")   # 旧路径保留为别名（决策 A）
async def chat(body: ChatRequest, principal: Principal = Depends(get_principal)) -> Response:
    """Agent 问答（§3.5.7）。/chat 完全走 Agent 图——决策 A（3d-5），RAG 直答路径退役；kb_id 只做归属校验：检索哪个库由模型通过工具决定。
    决策模型没配 → 50301（流开始前）；流开始后的故障由 run_turn 发 error 事件并落库，这里不重复兜。"""
    query = body.query.strip()
    if not query:
        raise ApiError(ErrorCode.BAD_PARAM, "问题不能为空", data={"field": "query"})
    if body.kb_id is not None:
        await kb_owned(body.kb_id)
    if factory.get_chat_model(get_settings().agent.decision_model) is None:   # agent_node 每一步都会 ModelUnavailable
        raise ApiError(ErrorCode.DEPENDENCY_UNAVAILABLE, "模型未配置，暂时不能问答")
    try:
        plan = await chat_service.start_turn(principal.tenant_id, user_id=user_uuid(principal),
                                              session_id=body.session_id, query=query,
                                              is_admin=principal.role == "admin")
    except chat_service.ChatError as e:
        raise ApiError(e.code, e.message, data=e.data) from e
    events = agent_chat.run_turn(plan, tenant_id=principal.tenant_id, role=principal.role, query=query)
    if not body.stream:
        return ApiResponse(data=_merged([event async for event in events]))
    return _stream(events)


class ApproveRequest(BaseModel):
    approve: bool
    comment: str | None = Field(default=None, max_length=500)

@router.post("/{turn_id}/approve")
async def approve_turn(turn_id: uuid.UUID, body: ApproveRequest,
    principal: Principal = Depends(require_roles("admin", "member"))) -> Response:
    """批准/拒绝写工具（§3.5.5）：不在等待 → 40902；否则记审计，Command(resume) 从 checkpoint 恢复，回一条新的 SSE 流。
    批准必须由人发起：这条路由是图外唯一的入口，图里没有通往它的路径。"""
    try:
        plan = await agent_chat.begin_approval(principal.tenant_id, turn_id, user_id=user_uuid(principal),
                                              approve=body.approve, comment=body.comment, is_admin=principal.role == "admin")
    except chat_service.ChatError as e:
        raise ApiError(e.code, e.message, data=e.data) from e
    resume = agent_chat.RESUME_APPROVE if body.approve else agent_chat.RESUME_REJECT
    events = agent_chat.run_turn(plan, tenant_id=principal.tenant_id, role=principal.role, query="", resume=resume)
    return _stream(events)


class FeedbackIn(BaseModel):
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)


@router.post("/{turn_id}/feedback")
async def feedback_turn(turn_id: uuid.UUID, body: FeedbackIn,
                       principal: Principal = Depends(get_principal)) -> Response:
    """点赞/点踩：轮次属于本租户 → 覆盖写 turns.feedback（幂等）；否则 40401，进行中 40001。"""
    try:
        fb = await chat_service.set_turn_feedback(principal.tenant_id, turn_id, rating=body.rating,
                                                  comment=body.comment, user_id=user_uuid(principal))
    except chat_service.ChatError as e:
        raise ApiError(e.code, e.message, data=e.data) from e
    return ApiResponse(data={"turn_id": str(turn_id), **fb})
