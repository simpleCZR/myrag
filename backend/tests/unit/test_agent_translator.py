"""Translator（3d-4a）：节点更新 -> 结构事件。纯逻辑，不碰图、模型、库。"""
from langchain_core.messages import AIMessage

from app.core.agent.translator import PREVIEW_CHARS, Translator, event
from app.core.config.constants import SSEEvent


def _ai(*calls: dict) -> AIMessage:
    """calls 是 AIMessage.tool_calls 里那种 dict：{"id", "name", "args"}。"""
    return AIMessage(content="", tool_calls=list(calls) or None)


def _step(call_id: str, status: str, **extra) -> dict:
    return {"call_id": call_id, "name": "knowledge_search", "args_masked": {}, "status": status, **extra}


def test_agent_update_emits_tool_calls_and_progress():
    t = Translator(max_steps=5)
    out = t.on_update("agent", {"messages": [_ai({"id": "c1", "name": "knowledge_search", "args": {"query": "q"}},
                                               {"id": "c2", "name": "list_knowledge_bases", "args": {}})],
                                "steps": [_step("c1", "running", args_masked={"query": "q"}), _step("c2", "running")]})
    assert [e["event"] for e in out] == [SSEEvent.TOOL_CALL, SSEEvent.TOOL_CALL, SSEEvent.STEP]
    assert out[0]["data"] == {"call_id": "c1", "name": "knowledge_search", "args_masked": {"query": "q"}}
    assert out[1]["data"] == {"call_id": "c2", "name": "list_knowledge_bases", "args_masked": {}}
    assert out[2]["data"] == {"index": 2, "max_steps": 5}


def test_agent_final_update_emits_nothing():
    """模型自己收尾：token 由 messages 流模式出，这里不发结构事件。"""
    out = Translator().on_update("agent", {"messages": [AIMessage(content="答")], "stop_reason": "final", "route": "rag"})
    assert out == []


def test_tools_update_emits_results_once():
    t = Translator()
    steps = [_step("c1", "ok", result="命中:q" * 100), _step("c2", "failed", error="超时"), _step("c3", "running")]
    first = t.on_update("tools", {"messages": [], "steps": steps})
    assert [(e["event"], e["data"]["call_id"], e["data"]["status"]) for e in first] == [
        (SSEEvent.TOOL_RESULT, "c1", "ok"), (SSEEvent.TOOL_RESULT, "c2", "failed")]
    assert first[0]["data"]["preview"] == ("命中:q" * 100)[:PREVIEW_CHARS]
    assert first[0]["data"]["name"] == "knowledge_search"
    assert first[1]["data"]["preview"] == "超时"
    assert t.on_update("tools", {"messages": [], "steps": steps}) == []


def test_approve_update_reports_skipped_with_empty_preview():
    out = Translator().on_update("approve", {"messages": [], "steps": [_step("c1", "skipped")]})
    assert [(e["event"], e["data"]["status"], e["data"]["preview"]) for e in out] == [(SSEEvent.TOOL_RESULT, "skipped", "")]


def test_finalize_update_emits_degraded():
    out = Translator().on_update("finalize", {"messages": []})
    assert out == [event(SSEEvent.DEGRADED, {"reason": "max_steps", "fallback": "forced_answer"})]


def test_interrupt_payload_is_forwarded_masked():
    out = Translator().on_interrupt({"type": "approval_required", "call_id": "c9", "name": "danger", "args_masked": {"target": "x"}})
    assert out == {"event": SSEEvent.INTERRUPT, "data": {"call_id": "c9", "name": "danger", "args_masked": {"target": "x"}, "reason": "approval_required"}}

def test_tool_call_args_come_from_steps_masked():
    """参数只从 steps 的 args_masked 取（§2.4）：节点已脱敏截断，AI 消息上的原始 args 不出网。"""
    long = "x" * 500
    masked = {"text": long[:200] + "…", "n": "3"}
    out = Translator().on_update("agent", {
        "messages": [_ai({"id": "c1", "name": "t", "args": {"text": long, "n": 3}})],
        "steps": [_step("c1", "running", args_masked=masked)]})
    assert out[0]["data"] == {"call_id": "c1", "name": "t", "args_masked": masked}
