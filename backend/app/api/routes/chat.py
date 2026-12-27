"""聊天接口（§3.2）：POST /api/v1/chat，SSE 流式回吐，事件名见 constants.SSEEvent。
流开始前的拒绝走统一错误包；流开始后的故障只发 error 事件，那时响应头已经发出。"""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import get_principal, kb_owned, user_uuid
from app.api.errors import ApiError, ApiResponse
from app.api.security import Principal
from app.core.config.constants import ErrorCode, SSEEvent
from app.core.models import factory
from app.core.services import chat as chat_service

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

MAX_QUERY = 4000


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY)
    session_id: uuid.UUID | None = None       # 不传：新会话
    kb_id: uuid.UUID | None = None            # 不传：不检索，纯聊天
    stream: bool = True                       # false：把事件合起来走一次普通响应


def _sse(event: dict) -> bytes:
    data = json.dumps(event["data"], ensure_ascii=False)
    return f"event: {event['event']}\ndata: {data}\n\n".encode("utf-8")


def _merged(events: list[dict]) -> dict:
    data: dict = {"answer": "", "citations": [], "degraded": []}
    for event in events:
        name, body = event["event"], event["data"]
        if name == SSEEvent.TOKEN:
            data["answer"] += body["text"]
        elif name in (SSEEvent.CITATION, SSEEvent.DEGRADED):
            data["citations" if name == SSEEvent.CITATION else "degraded"].append(body)
        elif name == SSEEvent.TURN_END:
            data.update(body)
    return data


@router.post("")
async def chat(body: ChatRequest, principal: Principal = Depends(get_principal)) -> Response:
    query = body.query.strip()
    if not query:
        raise ApiError(ErrorCode.BAD_PARAM, "问题不能为空", data={"field": "query"})
    if body.kb_id is not None:
        await kb_owned(body.kb_id)            # 别的租户的库：40401
    llm = factory.get_llm()
    if llm is None and body.kb_id is None:    # 既不能检索也没有模型，没有可答的东西
        raise ApiError(ErrorCode.DEPENDENCY_UNAVAILABLE, "模型未配置，暂时不能问答")
    try:
        plan = await chat_service.start_turn(principal.tenant_id, user_id=user_uuid(principal),
                                              session_id=body.session_id, query=query)
    except chat_service.ChatError as e:
        raise ApiError(e.code, e.message, data=e.data) from e
    retriever = chat_service.build_retriever(principal.tenant_id) if body.kb_id is not None else None
    events = chat_service.run_turn(plan, tenant_id=principal.tenant_id, query=query,
                                   kb_id=body.kb_id, retriever=retriever, llm=llm)
    if not body.stream:
        return ApiResponse(data=_merged([event async for event in events]))

    async def stream() -> AsyncIterator[bytes]:
        async for event in events:
            yield _sse(event)

    return StreamingResponse(stream(), media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
