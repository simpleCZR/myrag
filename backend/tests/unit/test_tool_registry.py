import pytest
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.mcp import tool_registry as tr


class EchoArgs(BaseModel):
    x: int = Field(description="value")


def test_infer_side_effect():
    assert tr.infer_side_effect("knowledge_search") is False
    assert tr.infer_side_effect("list_knowledge_bases") is False
    # no read/write hint -> treated as write; also proves "get" inside "budget" is NOT a substring match
    assert tr.infer_side_effect("budget_check") is True
    assert tr.infer_side_effect("send_email") is True
    assert tr.infer_side_effect("search_and_delete") is True         # write hint wins
    assert tr.infer_side_effect("transform_report") is True         # unknown -> write
    assert tr.infer_side_effect("delete_thing", {"readOnlyHint": True}) is False    # annotation wins
    assert tr.infer_side_effect("read_thing", {"readOnlyHint": False}) is True


def test_duplicate_name_rejected():
    tr.reset_for_test()
    t = StructuredTool.from_function(func=lambda x: x, name="dup", description="d")
    tr.register(t, side_effect=False)
    with pytest.raises(ValueError):
        tr.register(t, side_effect=False)


def test_acl_hides_tools_from_unauthorized_roles():
    tr.reset_for_test()
    tr.register(StructuredTool.from_function(func=lambda: 1, name="public", description="d"), side_effect=False)
    tr.register(StructuredTool.from_function(func=lambda: 2, name="admin_tool", description="d"),
                side_effect=True, roles=("admin",))
    assert [t.name for t in tr.tools_for("member", {})] == ["public"]
    assert [t.name for t in tr.tools_for("admin", {})] == ["public", "admin_tool"]
    # unregistered in acl -> open to every signed-in role; acl can also narrow a tool
    assert [t.name for t in tr.tools_for("viewer", {})] == ["public"]
    assert [t.name for t in tr.tools_for("admin", {"admin_tool": ["member"]})] == ["public"]
    assert [t.name for t in tr.tools_for("member", {"admin_tool": ["member"]})] == ["public"]   # acl cannot widen a tool-declared restriction
    assert tr.is_write("admin_tool") is True and tr.is_write("public") is False


async def test_async_structured_tool_invokes_and_unregisters():
    tr.reset_for_test()

    async def echo(x: int) -> int:
        return x * 2

    tool = tr.register_structured("echo", "doubles x", EchoArgs, coroutine=echo, side_effect=False)
    assert await tool.ainvoke({"x": 3}) == 6
    assert tr.names() == ["echo"]
    tr.unregister("echo")
    with pytest.raises(KeyError):
        tr.get("echo")
