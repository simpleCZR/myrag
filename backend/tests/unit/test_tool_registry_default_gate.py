"""B-perm-2：无门兜底——既没登记 roles、也不在 tools.acl 的写工具，对 readonly 与空角色不可见。

只读工具不受影响；任一道门存在时仍按门走，兜底不介入。"""
from __future__ import annotations

from collections.abc import Iterator
from pydantic import BaseModel

import pytest

from app.core.mcp import tool_registry as tr


class _In(BaseModel):
    q: str = ""


def _noop(**_: object) -> str:
    return "ok"


def _names(tools: list) -> list[str]:
    return [t.name for t in tools]


@pytest.fixture()
def reg() -> Iterator[None]:
    tr.reset_for_test()
    tr.register_structured("t_read", "只读", _In, func=_noop, side_effect=False)
    tr.register_structured("t_write", "写，无门", _In, func=_noop, side_effect=True)
    tr.register_structured("t_gated", "写，工具级门 admin", _In, func=_noop, side_effect=True, roles=("admin",))
    yield
    tr.reset_for_test()


def test_ungated_write_hidden_for_readonly_and_empty_role(reg: None) -> None:
    assert _names(tr.tools_for("readonly", {})) == ["t_read"]
    assert _names(tr.tools_for("", {})) == ["t_read"]


def test_ungated_write_still_visible_to_admin_and_member(reg: None) -> None:
    assert _names(tr.tools_for("admin", {})) == ["t_read", "t_write", "t_gated"]
    assert _names(tr.tools_for("member", {})) == ["t_read", "t_write"]


def test_acl_is_a_gate_and_fallback_does_not_override_it(reg: None) -> None:
    # acl 登记了 t_write 允许 readonly：门存在，按门走；只读工具没登记也照旧可见
    tools = tr.tools_for("readonly", {"t_write": ("admin", "member", "readonly")})
    assert _names(tools) == ["t_read", "t_write"]