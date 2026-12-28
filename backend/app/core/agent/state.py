"""AgentState（§3.5.2）：一轮图执行的共享状态。
messages 只在一轮内存活；跨轮历史从 turns 表重建后由 session_node 放进 history。"""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    turn_id: str
    session_id: str
    tenant_id: str
    trace_id: str
    query: str
    history: list[tuple[str, str]]                  # [(q, a)]，session_node 产出
    context_summary: str
    recalled_memories: list[str]
    messages: Annotated[list[AnyMessage], add_messages]   # 本轮内的对话轨迹
    steps: list[dict]                                # [{call_id, name, args_masked, status}]
    citations: list[dict]
    table_results: list[dict]
    sub_queries: list[str]
    degraded_flags: list[str]
    token_in: int
    token_out: int
    prompt_ver: str
    stop_reason: str | None                                # StopReason 的值
    route: str                                      # TurnRoute 的值
    pending_approval: dict | None                  # 挂起中的写工具调用
