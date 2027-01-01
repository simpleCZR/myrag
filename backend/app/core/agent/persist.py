"""落库（§3.5.6）：轮次收尾时把 turns 行补全、每步工具调用写 tool_calls、token/步数 span 写 traces。
只在 memory_node（正常收尾）和 run_turn 的四条非正常出口（墙钟 / 异常 / 挂起 / 客户端断开）各调一次。挂起（写工具等人批准，stop_reason=interrupted）不算结束：status=waiting_user，不写 finished_at 和答案。
turns 没有 token 列，token 与步数走 traces 的 span。重放同一轮先删旧 tool_calls 再写（uq(turn_id, seq)）。"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from langchain_core.messages import AIMessage
from sqlalchemy import delete, update
from sqlalchemy.sql import func

from app.core.db import session_scope
from app.core.db.models import StopReason, ToolCall, ToolCallStatus, Trace, Turn, TurnStatus

STATUS_BY_STOP = {
    StopReason.final: TurnStatus.completed,
    StopReason.forced: TurnStatus.completed,        # 触顶不是故障
    StopReason.interrupted: TurnStatus.waiting_user,  # 等人批准（9-3）
    StopReason.failed: TurnStatus.failed,
    StopReason.cancelled: TurnStatus.cancelled,
}


def turn_status(stop_reason: str | None) -> TurnStatus:
    """stop_reason → turns.status。没写或不是合法值一律 failed（fail closed：异常退出不能留成 running）。"""
    if stop_reason is None:
        return TurnStatus.failed
    try:
        return STATUS_BY_STOP.get(StopReason(stop_reason), TurnStatus.failed)
    except ValueError:                      # 库里/状态里出现枚举外的值：按失败处理，不让它留成 running
        return TurnStatus.failed


def answer_of(messages) -> str:
    """答案 = 最后一条 AIMessage.content；没有 AI 消息就是空串。"""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


def _ts(v: object, fallback: datetime) -> datetime:
    """steps 里的 epoch 秒转带时区 datetime；缺失或非法回退 fallback（旧 checkpoint / 测试）。"""
    try:
        return datetime.fromtimestamp(float(v), tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return fallback


def rows_from_steps(steps, turn_id: str, tenant_id: str) -> list[ToolCall]:
    """state.steps → tool_calls 行，seq 从 1 起。args 用脱敏后的；没结束的（running）不写 finished_at、不写 error。"""
    now = datetime.now(timezone.utc)
    rows: list[ToolCall] = []
    for seq, step in enumerate(steps, 1):
        status = ToolCallStatus(step.get("status", ToolCallStatus.running))
        rows.append(ToolCall(
            tenant_id=tenant_id, turn_id=uuid.UUID(turn_id), seq=seq,
            tool_name=step["name"], args=dict(step.get("args_masked") or {}),
            result={"text": step["result"]} if step.get("result") else None,
            status=status,
            error_msg=step.get("error") or "" if status in (ToolCallStatus.failed, ToolCallStatus.skipped) else "",
            started_at=_ts(step.get("started_at"), now), finished_at=_ts(step.get("finished_at"), now) if status != ToolCallStatus.running else None))
    return rows


async def persist_turn(tenant_id: str, state: dict, *, error: str | None = None,
                       spans: list[tuple[str, dict]] | None = None) -> None:
    """state = 图的终态（或出错时的快照）。error 只进 degraded，不改变已写好的 stop_reason。"""
    stop = state.get("stop_reason")
    status = turn_status(stop)
    waiting = status == TurnStatus.waiting_user
    degraded = {"items": list(state.get("degraded_flags") or [])}
    if error:
        degraded["items"].append(f"turn_failed: {error}")
    turn_id = uuid.UUID(state["turn_id"])
    async with session_scope(tenant_id) as session:
        await session.execute(
            update(Turn).where(Turn.id == turn_id).values(
                answer="" if waiting else answer_of(state.get("messages") or []),
                route=state.get("route"), degraded=degraded,
                citations=list(state.get("citations") or []),
                status=status, stop_reason=stop, prompt_ver=state.get("prompt_ver"),
                finished_at=None if waiting else func.now())
            .execution_options(synchronize_session=False))
        await session.execute(delete(ToolCall).where(ToolCall.turn_id == turn_id))
        for row in rows_from_steps(state.get("steps") or [], state["turn_id"], tenant_id):
            session.add(row)
        for name, data in spans or []:
            session.add(Trace(tenant_id=tenant_id, turn_id=turn_id, trace_id=state["trace_id"],
                             span_name=name, span_data=data))
