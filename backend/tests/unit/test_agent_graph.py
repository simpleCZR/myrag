"""图装配单测：InMemorySaver + 脚本化假模型，persist_turn 换成记录器，不碰 DB。
覆盖：只读工具闭环、写工具挂起/批准/拒绝/开关关、触顶强制收尾、ask_user 反问、memory_node 只在收尾调一次。"""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langchain_core.messages import ToolMessage
from pydantic import BaseModel

from app.core.agent import graph, nodes
from app.core.config.settings import AgentConfig, Settings
from app.core.db.models import StopReason, ToolCallStatus, TurnRoute
from app.core.mcp import tool_registry as registry
from app.core.mcp.builtin import AskUserArgs, ask_user

try:
    from tests.unit.test_agent_nodes import ScriptedModel, SearchArgs
except ImportError:
    from test_agent_nodes import ScriptedModel, SearchArgs      # pytest prepend 导入模式：兄弟文件直接 import


class DangerArgs(BaseModel):
    target: str = ""


TID = "00000000-0000-0000-0000-000000000001"


def _input(query: str = "q") -> dict:
    return {"turn_id": TID, "session_id": TID, "tenant_id": "t1", "trace_id": "tr1", "query": query}


CONFIG = {"configurable": {"thread_id": "th1", "role": "member"}}


@pytest.fixture
def env(monkeypatch):
    registry.reset_for_test()
    settings = Settings(agent=AgentConfig(decision_model="light", answer_model="strong", node_timeout_seconds=1))
    monkeypatch.setattr(nodes, "get_settings", lambda: settings)
    monkeypatch.setattr(graph, "get_settings", lambda: settings)   # graph 的路由自己 import 了 get_settings
    models: dict = {}
    monkeypatch.setattr(nodes.factory, "get_chat_model", lambda role=None: models.get(role))
    saved: list = []

    async def fake_persist(tenant_id, state, *, error=None, spans=None):
        saved.append((tenant_id, dict(state), error, spans))

    monkeypatch.setattr(graph, "persist_turn", fake_persist)

    async def fake_search(query: str, kb_id: str = "") -> str:
        return f"命中:{query}"

    ran: list = []

    async def danger(target: str = "") -> str:
        ran.append(target)
        return f"已删除:{target}"

    registry.register_structured("knowledge_search", "检索", SearchArgs, coroutine=fake_search, side_effect=False)
    registry.register_structured("ask_user", "反问", AskUserArgs, coroutine=ask_user, side_effect=False)
    registry.register_structured("danger", "删除", DangerArgs, coroutine=danger, side_effect=True)
    return models, saved, ran, settings


async def test_read_tool_loop_persists_once(env):
    models, saved, ran, _ = env
    call = {"tool_calls": [{"name": "knowledge_search", "args": {"query": "q", "kb_id": "k"}}]}
    models["light"] = ScriptedModel(script=[call, {"content": "草稿"}])
    models["strong"] = ScriptedModel(script=[{"content": "正式"}])
    final = await graph.build_graph(InMemorySaver()).ainvoke(_input(), CONFIG)
    assert (final["stop_reason"], final["route"], final["prompt_ver"]) == (StopReason.final, TurnRoute.rag, "1")
    assert final["messages"][-1].content == "正式" and ran == []
    assert final["steps"][0]["status"] == ToolCallStatus.ok and final["steps"][0]["result"] == "命中:q"
    assert len(saved) == 1 and saved[0][0] == "t1" and saved[0][3][0][0] == "agent"   # memory_node 只在收尾调一次


async def test_write_tool_waits_for_approval_then_runs(env):
    models, saved, ran, _ = env
    call = {"tool_calls": [{"name": "danger", "args": {"target": "x"}}]}
    models["light"] = ScriptedModel(script=[call, {"content": "done"}])
    models["strong"] = ScriptedModel(script=[{"content": "最终"}])
    g = graph.build_graph(InMemorySaver())
    first = await g.ainvoke(_input(), CONFIG)
    assert first["__interrupt__"][0].value["name"] == "danger"          # 挂起，等人
    assert first["stop_reason"] == StopReason.interrupted and ran == [] and saved == []
    second = await g.ainvoke(Command(resume=True), CONFIG)              # 批准：接着跑
    assert ran == ["x"] and second["stop_reason"] == StopReason.final
    assert second["steps"][0]["status"] == ToolCallStatus.ok and second["pending_approval"] is None
    assert second["messages"][-1].content == "最终" and len(saved) == 1


async def test_write_tool_rejected_is_skipped(env):
    models, saved, ran, _ = env
    models["light"] = ScriptedModel(script=[{"tool_calls": [{"name": "danger", "args": {"target": "x"}}]}, {"content": "ok"}])
    models["strong"] = ScriptedModel(script=[{"content": "好的"}])
    g = graph.build_graph(InMemorySaver())
    await g.ainvoke(_input(), CONFIG)
    second = await g.ainvoke(Command(resume="reject"), CONFIG)
    assert ran == [] and second["steps"][0]["status"] == ToolCallStatus.skipped
    refused = [m.content for m in second["messages"] if isinstance(m, ToolMessage) and "拒绝" in m.content]
    assert len(refused) == 1 and second["messages"][-1].content == "好的" and len(saved) == 1


async def test_hitl_disabled_means_reject(env):
    models, saved, ran, settings = env
    settings.agent.hitl.enabled = False                               # 红线 27：开关关 = 一律拒绝
    models["light"] = ScriptedModel(script=[{"tool_calls": [{"name": "danger", "args": {"target": "x"}}]}, {"content": "ok"}])
    models["strong"] = ScriptedModel(script=[{"content": "好的"}])
    final = await graph.build_graph(InMemorySaver()).ainvoke(_input(), CONFIG)
    assert "__interrupt__" not in final and ran == []
    assert final["steps"][0]["status"] == ToolCallStatus.skipped and final["stop_reason"] == StopReason.final


async def test_step_cap_goes_to_finalize(env):
    models, saved, _, settings = env
    settings.agent.max_steps = 1
    call = {"tool_calls": [{"name": "knowledge_search", "args": {"query": "q", "kb_id": "k"}}]}
    models["light"] = ScriptedModel(script=[call])
    models["strong"] = ScriptedModel(script=[{"content": "尽力答"}])
    final = await graph.build_graph(InMemorySaver()).ainvoke(_input(), CONFIG)
    assert final["stop_reason"] == StopReason.forced and final["messages"][-1].content == "尽力答"
    assert nodes.FINALIZE_INSTRUCTION in models["strong"].seen[0] and len(saved) == 1


async def test_ask_user_ends_turn_as_clarify(env):
    models, saved, _, _ = env
    models["light"] = ScriptedModel(script=[{"tool_calls": [{"name": "ask_user", "args": {"question": "哪个库？"}}]}])
    final = await graph.build_graph(InMemorySaver()).ainvoke(_input(), CONFIG)
    assert (final["stop_reason"], final["route"]) == (StopReason.final, TurnRoute.clarify)
    assert final["messages"][-1].content == "哪个库？" and "strong" not in models and len(saved) == 1


def test_routers_read_only_state():
    assert graph.route_after_agent({"messages": []}) == "memory"
    assert graph.route_after_tools({"pending_approval": {"name": "x"}}) == "approve"
    assert graph.route_after_tools({"stop_reason": "final", "steps": []}) == "memory"
    assert graph.route_after_tools({"steps": [{}] * 5}) == "finalize"      # 默认 max_steps=5，>= 触顶
    assert graph.route_after_tools({"steps": [{}] * 4}) == "agent"
