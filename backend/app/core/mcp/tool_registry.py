"""工具统一注册（§3.5.4，9-2）：唯一注册点，向 LangGraph 暴露 StructuredTool；图节点不认识具体工具。

读写判定（红线 27）：显式声明为准。未声明时看 MCP annotations（readOnlyHint），再看名称启发式，
拿不准一律按写处理。权限矩阵 tools.acl：工具名 → 允许角色，无权限的工具不进入模型的工具列表；
矩阵里没登记的工具对所有登录用户开放（写工具除外：对 readonly 与空角色不可见）。红线 23：本模块不引用 models 下的 providers 包。"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel

WRITE_HINTS = frozenset({"write", "create", "delete", "update", "insert", "remove", "send", "submit", "exec", "run", "cancel"})
READ_HINTS = frozenset({"search", "list", "get", "query", "lookup", "read", "fetch", "count"})
WRITE_CN = ("删除", "修改", "写入", "发送", "提交", "执行", "新增")
READ_CN = ("检索", "搜索", "查询", "列表", "读取", "获取")


def infer_side_effect(name: str, annotations: Mapping[str, Any] | None = None) -> bool:
    """True = 写类（调用前需人批准）。英文按整词匹配，避免 "budget" 里的 "get" 这种子串误判。"""
    if annotations is not None:
        if annotations.get("readOnlyHint") is True:
            return False
        if annotations.get("readOnlyHint") is False:
            return True
    low = name.lower()
    tokens = set(re.split(r"[^a-z0-9]+", low))
    if tokens & WRITE_HINTS or any(h in low for h in WRITE_CN):
        return True
    if tokens & READ_HINTS or any(h in low for h in READ_CN):
        return False
    return True    # 拿不准按写处理


class ToolMeta(BaseModel):
    side_effect: bool
    roles: tuple[str, ...] | None = None    # None = 看 settings.tools.acl
    mcp: bool = False


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}    # 注册顺序 = 暴露给模型的顺序
        self._meta: dict[str, ToolMeta] = {}

    def register(self, tool: BaseTool, *, side_effect: bool,
                 roles: Sequence[str] | None = None, mcp: bool = False) -> BaseTool:
        if not tool.name:
            raise ValueError("tool without a name")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        self._meta[tool.name] = ToolMeta(side_effect=side_effect, roles=tuple(roles) if roles else None, mcp=mcp)
        return tool

    def unregister(self, name: str) -> None:
        """MCP 断连时把工具从列表移除（§3.5.8）。不存在就是 KeyError，不静默。"""
        del self._tools[name]
        del self._meta[name]

    def get(self, name: str) -> BaseTool:
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def meta(self, name: str) -> ToolMeta:
        return self._meta[name]

    def is_write(self, name: str) -> bool:
        return self._meta[name].side_effect

    def visible(self, name: str, role: str, acl: Mapping[str, Sequence[str]]) -> bool:
        declared = self._meta[name].roles
        allowed = acl.get(name)
        gates = [r for r in (declared, allowed) if r is not None]
        if not gates:    # 无门兜底：写工具不给 readonly 和空角色，只读工具照旧对登录用户开放
            return not (self._meta[name].side_effect and role in ("readonly", ""))
        return all(role in g for g in gates)   # 有门：tool-level roles 与 acl 都要过（更严者赢）；无门见上面的兜底

    def tools_for(self, role: str, acl: Mapping[str, Sequence[str]] | None = None) -> list[BaseTool]:
        """给某个角色的模型工具列表。acl 不传则读 settings.tools.acl。"""
        if acl is None:
            from app.core.config.settings import get_settings    # 延迟 import：单测传 acl 时不碰配置
            acl = get_settings().tools.acl
        return [t for name, t in self._tools.items() if self.visible(name, role, acl)]


_default = ToolRegistry()


def register_structured(name: str, description: str, args_schema: type[BaseModel], *,
                        coroutine: Callable[..., Any] | None = None, func: Callable[..., Any] | None = None,
                        side_effect: bool, roles: Sequence[str] | None = None) -> BaseTool:
    """内置工具的登记入口：一个 args_schema 一个 StructuredTool，读写属性必须显式写出来。"""
    tool = StructuredTool.from_function(func=func, coroutine=coroutine, name=name,
                                        description=description, args_schema=args_schema)
    return register(tool, side_effect=side_effect, roles=roles)


def register(tool: BaseTool, **kw: Any) -> BaseTool: return _default.register(tool, **kw)
def unregister(name: str) -> None: _default.unregister(name)
def get(name: str) -> BaseTool: return _default.get(name)
def names() -> list[str]: return _default.names()
def meta(name: str) -> ToolMeta: return _default.meta(name)
def is_write(name: str) -> bool: return _default.is_write(name)
def tools_for(role: str, acl: Mapping[str, Sequence[str]] | None = None) -> list[BaseTool]:
    return _default.tools_for(role, acl)


def reset_for_test() -> None:
    """测试用：换一个空注册表。"""
    global _default
    _default = ToolRegistry()
