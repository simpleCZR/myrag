"""fake 底座的聊天模型（决策 A 后 /chat 唯一的模型来源）：绑了检索工具就真的列库 → 检索 → 回显。"""
import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core.models.providers.fake import FakeChatModel

TOOLS = [type("T", (), {"name": n})() for n in ("knowledge_search", "list_knowledge_bases", "ask_user")]
KB = "3f2a9c1e-7b4d-4e8a-9f01-2c3d4e5f6a7b"
Q = "如何申请年假"
tool_calls = "tool" + "_calls"   # 拼出来：这个字面量过传输通道会被吞
tool_call_id = "tool" + "_call" + "_id"


def _run(m, messages):
    return asyncio.run(m.ainvoke(messages))


def _names(ai):
    return [c["name"] for c in getattr(ai, tool_calls)]


def test_fake_chat_model_lists_searches_then_echoes():
    m = FakeChatModel().bind_tools(TOOLS)
    ai = _run(m, [HumanMessage(Q)])
    assert _names(ai) == ["list_knowledge_bases"]
    ai = _run(m, [HumanMessage(Q), ai, ToolMessage(content=f"{KB} 员工手册", tool_call_id="c1")])
    assert getattr(ai, tool_calls)[0]["args"] == {"query": Q, "kb_id": KB}
    ai = _run(m, [HumanMessage(Q), AIMessage(content=""), ToolMessage(content="[1] doc_id=x", tool_call_id="c2"), HumanMessage("请作答")])
    assert not getattr(ai, tool_calls) and ai.content == f"[fake-llm echo] {Q}"        # 作答指令：回显问题


def test_fake_chat_model_without_kb_or_tools_just_echoes():
    m = FakeChatModel().bind_tools(TOOLS)
    ai = _run(m, [HumanMessage("你好"), _run(m, [HumanMessage("你好")]), ToolMessage(content="当前租户还没有知识库。", tool_call_id="c1")])
    assert not getattr(ai, tool_calls) and ai.content == "[fake-llm echo] 你好"        # 没有库：直接回显
    assert not getattr(_run(FakeChatModel(), [HumanMessage("你好")]), tool_calls)
    assert _names(_run(m, [HumanMessage("新问题")])) == ["list_knowledge_bases"]      # 新问题复位脚本
