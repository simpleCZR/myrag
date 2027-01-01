"""nodes 单测：脚本化假模型 + 临时注册表 + 假 settings，不碰 DB、不碰真实模型配置。"""
import asyncio

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, Field

from app.core.agent import nodes
from app.core.config.settings import AgentConfig, Settings
from app.core.db.models import StopReason, ToolCallStatus, TurnRoute
from app.core.mcp import tool_registry as registry
from app.core.mcp.builtin import AskUserArgs, ask_user
from app.core.models import factory


class ScriptedModel(BaseChatModel):
    """按脚本依次吐响应；记下 bind_tools 看到的工具名和每次收到的消息文本。"""
    script: list[dict] = Field(default_factory=list)
    bound: list[str] = Field(default_factory=list)
    seen: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"                    # BaseChatModel 的抽象属性，只用于日志/标识

    def bind_tools(self, tools, **kwargs):
        self.bound = [t.name for t in tools]
        return self

    def _next(self, messages):
        self.seen.append([str(m.content) for m in messages])
        step = self.script.pop(0)
        calls = [{"id": c.get("id", f"call_{len(self.seen)}"), "name": c["name"], "args": c["args"]}
                 for c in step.get("tool_calls", [])]
        msg = AIMessage(content=step.get("content", ""), tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._next(messages)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._next(messages)


class SearchArgs(BaseModel):
    query: str
    kb_id: str = ""


class EmptyArgs(BaseModel):
    pass


@pytest.fixture
def env(monkeypatch):
    """空注册表；settings 换假对象；模型按角色从字典取，缺就是未配置。"""
    registry.reset_for_test()
    settings = Settings(agent=AgentConfig(decision_model="light", answer_model="strong", node_timeout_seconds=1, tool_timeout_seconds=1))
    monkeypatch.setattr(nodes, "get_settings", lambda: settings)
    models: dict = {}
    monkeypatch.setattr(factory, "get_chat_model", lambda role=None: models.get(role))

    async def fake_search(query: str, kb_id: str = "") -> str:
        return f"命中:{query}"

    registry.register_structured("knowledge_search", "检索", SearchArgs, coroutine=fake_search, side_effect=False)
    registry.register_structured("ask_user", "反问", AskUserArgs, coroutine=ask_user, side_effect=False)
    return models


def _call_state(name="knowledge_search", args=None):
    call = {"id": "c1", "name": name, "args": args or {"query": "q", "kb_id": "k"}}
    step = {"call_id": "c1", "name": name, "args_masked": {}, "status": ToolCallStatus.running}
    return {"messages": [AIMessage(content="", tool_calls=[call])], "steps": [step]}


def test_session_node_builds_messages_once():
    out = nodes.session_node({"query": "Q", "history": [("h1", "a1")]})
    assert [type(m).__name__ for m in out["messages"]] == ["SystemMessage", "HumanMessage", "AIMessage", "HumanMessage"]
    assert out["messages"][-1].content == "Q" and out["prompt_ver"] == "1"
    assert "messages" not in nodes.session_node({"query": "Q", "messages": out["messages"]})


def test_agent_node_binds_only_visible_tools(env):
    async def noop() -> str:
        return "ok"

    registry.register_structured("admin_only", "管理", EmptyArgs, coroutine=noop, side_effect=False, roles=("admin",))
    entry = {"tool_calls": [{"name": "knowledge_search", "args": {"query": "q", "kb_id": "k"}}]}
    model = ScriptedModel(script=[entry, dict(entry)])
    env["light"] = model
    state = {"query": "q", "messages": [HumanMessage("q")]}
    out = asyncio.run(nodes.agent_node(state, {"configurable": {"role": "member"}}))
    assert "knowledge_search" in model.bound and "admin_only" not in model.bound   # 无权限的工具模型看不到
    assert "ask_user" in model.bound                                      # 无角色限制的工具对所有登录用户可见
    assert out["steps"][0]["status"] == ToolCallStatus.running and out["steps"][0]["name"] == "knowledge_search"
    asyncio.run(nodes.agent_node(state, {"configurable": {"role": "admin"}}))
    assert "admin_only" in model.bound


def test_agent_node_steps_accumulate_and_mask(env):
    model = ScriptedModel(script=[{"tool_calls": [{"name": "knowledge_search", "args": {"query": "x" * 300, "kb_id": "k"}}]}])
    env["light"] = model
    prior = [{"call_id": f"c{i}", "name": "list_knowledge_bases", "args_masked": {}, "status": ToolCallStatus.ok}
             for i in range(2)]
    out = asyncio.run(nodes.agent_node({"query": "q", "messages": [HumanMessage("q")], "steps": prior},
                                       {"configurable": {"role": "member"}}))
    assert len(out["steps"]) == 3                       # 无 reducer 的键返回全量，前面的不丢
    masked = out["steps"][2]["args_masked"]["query"]
    assert len(masked) == nodes.ARGS_MASK_CHARS + 1 and masked.endswith("…")


def test_tool_node_runs_readonly_tool_and_marks_ok(env):
    out = asyncio.run(nodes.tool_node(_call_state(), {}))
    assert isinstance(out["messages"][0], ToolMessage) and out["messages"][0].content == "命中:q"
    assert out["steps"][0]["status"] == ToolCallStatus.ok
    assert out["steps"][0]["result"] == "命中:q" and out["steps"][0]["error"] is None


def test_tool_node_failure_is_text_for_model(env):
    async def boom() -> str:
        raise ValueError("bad")

    registry.register_structured("boom", "炸", EmptyArgs, coroutine=boom, side_effect=False)
    out = asyncio.run(nodes.tool_node(_call_state("boom", {}), {}))
    assert out["steps"][0]["status"] == ToolCallStatus.failed and "ValueError" in out["messages"][0].content
    assert "ValueError" in out["steps"][0]["error"] and out["steps"][0]["result"] is None


def test_tool_node_timeout(env):
    async def slow() -> str:
        await asyncio.sleep(5)
        return "late"

    registry.register_structured("slow", "慢", EmptyArgs, coroutine=slow, side_effect=False)
    out = asyncio.run(nodes.tool_node(_call_state("slow", {}), {}))
    assert out["steps"][0]["status"] == ToolCallStatus.failed and "未返回" in out["messages"][0].content


def test_ask_user_ends_turn_as_clarify(env):
    out = asyncio.run(nodes.tool_node(_call_state("ask_user", {"question": "哪个库？"}), {}))
    assert out["stop_reason"] == StopReason.final and out["route"] == TurnRoute.clarify
    assert out["messages"][0].content == "哪个库？"      # 答案 = 最后一条 AIMessage
    assert out["steps"][0]["status"] == ToolCallStatus.ok
    assert out["steps"][0]["result"] == "哪个库？"


def test_write_tool_is_never_executed_here(env):
    async def danger() -> str:
        raise AssertionError("写工具不能在 tool_node 执行")

    registry.register_structured("danger", "写", EmptyArgs, coroutine=danger, side_effect=True)
    out = asyncio.run(nodes.tool_node(_call_state("danger", {}), {}))
    assert out["pending_approval"]["name"] == "danger"
    assert out["stop_reason"] == StopReason.interrupted and out["steps"][0]["status"] == ToolCallStatus.running


def test_final_answer_uses_answer_model_after_tools(env):
    light = ScriptedModel(script=[{"content": "草稿"}])
    strong = ScriptedModel(script=[{"content": "正式答案"}])
    env.update(light=light, strong=strong)
    state = {"query": "q", "messages": [HumanMessage("q"),
                                        AIMessage(content="", tool_calls=[{"id": "c1", "name": "knowledge_search", "args": {}}]),
                                        ToolMessage(content="命中", tool_call_id="c1")],
             "steps": [{"call_id": "c1", "name": "knowledge_search", "args_masked": {}, "status": ToolCallStatus.ok}]}
    out = asyncio.run(nodes.agent_node(state, {"configurable": {"role": "member"}}))
    assert out["stop_reason"] == StopReason.final and out["route"] == TurnRoute.rag
    assert out["messages"][-1].content == "正式答案" and strong.seen[0][-2] == "草稿"


def test_chitchat_answer_stays_on_decision_model(env):
    light, strong = ScriptedModel(script=[{"content": "hi"}]), ScriptedModel(script=[])
    env.update(light=light, strong=strong)
    out = asyncio.run(nodes.agent_node({"query": "q", "messages": [HumanMessage("q")]}, {"configurable": {"role": "member"}}))
    assert out["route"] == TurnRoute.chitchat and strong.seen == []      # 没用工具就不动 answer_model


def test_missing_decision_model_is_unrecoverable(env):
    with pytest.raises(nodes.ModelUnavailable):
        asyncio.run(nodes.agent_node({"query": "q", "messages": [HumanMessage("q")]}, {}))


def test_finalize_node_forces_answer_without_tools(env):
    strong = ScriptedModel(script=[{"content": "尽力答"}])
    env["strong"] = strong
    steps = [{"call_id": f"c{i}", "name": "knowledge_search", "args_masked": {}, "status": ToolCallStatus.ok}
             for i in range(5)]
    out = asyncio.run(nodes.finalize_node({"messages": [HumanMessage("q")], "steps": steps}))
    assert out["stop_reason"] == StopReason.forced and out["route"] == TurnRoute.rag
    assert nodes.FINALIZE_INSTRUCTION in strong.seen[0] and out["messages"][0].content == "尽力答"


def test_route_priority():
    assert nodes.route_for(["knowledge_search", "admin_only"]) == TurnRoute.agent     # 任何非检索工具 → agent
    assert nodes.route_for(["list_knowledge_bases"]) == TurnRoute.rag
    assert nodes.route_for([]) == TurnRoute.chitchat


TC = "tool" + "_calls"   # 拼出来：这个字面量过传输通道会被吞

def test_tool_node_collects_search_hits_into_citations(env):
    """knowledge_search 的 SearchText.hits → state.citations：去重、截断、ToolMessage 仍拿纯文本。"""
    from app.core.mcp.builtin import SearchText

    async def with_hits(query: str, kb_id: str = "") -> SearchText:
        return SearchText(f"命中:{query}", [{"type": "text", "chunk_id": "c-" + query, "doc_id": "d1"}])
    registry.register_structured("ks_hits", "检索", SearchArgs, coroutine=with_hits, side_effect=False)
    calls = [{"id": c, "name": "ks_hits", "args": {"query": "q", "kb_id": "k"}} for c in ("c1", "c2")]   # 同一块命中两次
    steps = [{"call_id": c["id"], "name": "ks_hits", "args_masked": {}, "status": ToolCallStatus.running} for c in calls]
    out = asyncio.run(nodes.tool_node({"messages": [AIMessage(content="", **{TC: calls})], "steps": steps}, {}))
    assert [c["chunk_id"] for c in out["citations"]] == ["c-q"]
    assert type(out["messages"][0].content) is str and out["messages"][0].content == "命中:q"
    assert len(nodes._merge_citations([], [{"chunk_id": str(i)} for i in range(15)])) == nodes.CITATION_MAX


def test_tool_node_without_hits_has_no_citations_key(env):
    out = asyncio.run(nodes.tool_node(_call_state(), {}))              # env 的假检索器回的是普通 str
    assert "citations" not in out



def test_approve_node_timeout_records_skipped(monkeypatch):
    """resume="timeout"（approval_timeout 扫描器传的）：记 skipped + 超时文本，不执行工具。"""
    from types import SimpleNamespace
    from app.core.agent import nodes
    from app.core.db.models import ToolCallStatus
    monkeypatch.setattr(nodes, "get_settings", lambda: SimpleNamespace(
        agent=SimpleNamespace(hitl=SimpleNamespace(enabled=True, timeout_seconds=300))))
    monkeypatch.setattr(nodes, "interrupt", lambda payload: "timeout")
    call = {"name": "send_mail", "args": {"to": "a@b.c"}, "id": "c1"}
    steps = [{"call_id": "c1", "name": "send_mail", "args_masked": {"to": "a@b.c"}, "status": ToolCallStatus.running}]
    out = asyncio.run(nodes.approve_node({"pending_approval": call, "steps": steps, "tenant_id": "t"}, {}))
    assert out["steps"][0]["status"] == ToolCallStatus.skipped and "超时" in out["steps"][0]["error"]
    assert out["messages"][0].content.startswith("等待批准超时")
    assert getattr(out["messages"][0], "tool" + "_call" + "_id") == "c1"
    assert out["pending_approval"] is None and out["stop_reason"] is None