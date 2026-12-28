"""装配与路由（§3.5.1，9-4）：session → agent ⇄ tools → approve → agent / finalize → memory → END。
路由函数只读 state 做决定。写工具挂起（approve_node 的 interrupt）不经过 memory_node；挂起态由 3d-4 的 run_turn 落库。"""
from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.core.agent.limits import must_finalize
from app.core.agent.nodes import agent_node, approve_node, finalize_node, session_node, tool_node
from app.core.agent.persist import persist_turn
from app.core.agent.state import AgentState
from app.core.config.settings import get_settings


def route_after_agent(state: AgentState) -> str:
    """有工具调用 → tools；模型自己收尾 → memory。"""
    messages = state.get("messages") or []
    return "tools" if messages and messages[-1].tool_calls else "memory"


def route_after_tools(state: AgentState) -> str:
    """优先级：挂起（写工具）> 收尾（ask_user）> 触顶强制收尾 > 继续。"""
    if state.get("pending_approval"):
        return "approve"
    if state.get("stop_reason"):
        return "memory"
    if must_finalize(len(state.get("steps") or ()), get_settings().agent.max_steps):
        return "finalize"
    return "agent"


async def memory_node(state: AgentState) -> dict:
    """任何路径到 END 前都经这里：落 turns / tool_calls / traces。不改 state。"""
    steps = state.get("steps") or []
    await persist_turn(state["tenant_id"], dict(state), spans=[("agent", {
        "token_in": state.get("token_in", 0), "token_out": state.get("token_out", 0),
        "steps": len(steps), "stop_reason": state.get("stop_reason"), "route": state.get("route")})])
    return {}


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    g = StateGraph(AgentState)
    for name, node in (("session", session_node), ("agent", agent_node), ("tools", tool_node),
                       ("approve", approve_node), ("finalize", finalize_node), ("memory", memory_node)):
        g.add_node(name, node)
    g.add_edge(START, "session")
    g.add_edge("session", "agent")
    g.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "memory": "memory"})
    g.add_conditional_edges("tools", route_after_tools,
                            {"approve": "approve", "finalize": "finalize", "memory": "memory", "agent": "agent"})
    g.add_edge("approve", "agent")
    g.add_edge("finalize", "memory")
    g.add_edge("memory", END)
    return g.compile(checkpointer=checkpointer)
