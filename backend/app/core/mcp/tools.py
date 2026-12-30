"""MCP 工具形变层（§3.5.8）：服务器 tools/list 的条目 → 注册表能用的 pydantic 参数模型；tools/call 结果 → 给模型看的文本。
纯函数、不做 IO。命名 mcp__<server>__<tool>：不与内置工具撞名，tools.acl 也按这个全名配。"""
from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

TYPE_MAP: dict[str, type] = {"integer": int, "number": float, "string": str, "boolean": bool, "array": list, "object": dict}
TRUNCATED_MARK = "\n…[结果已截断：原长 {n} 字符，上限 {m}]"
EMPTY_RESULT = "(空结果)"
ERROR_PREFIX = "工具返回错误："
MCP_PREFIX = "mcp__"


def tool_name(server: str, tool: str) -> str:
    return f"{MCP_PREFIX}{server}__{tool}"


def parse_tool_name(name: str) -> tuple[str, str] | None:
    """mcp__web__search → (web, search)；不是 MCP 命名返回 None。"""
    parts = name.split("__")
    if len(parts) != 3 or parts[0] != "mcp" or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]


def schema_to_model(schema: dict[str, Any] | None) -> type[BaseModel]:
    """inputSchema → pydantic 模型。字段类型粗映射；required 必填；可选字段允许缺省（无 default 则 None）；
    minimum/maximum → ge/le；enum 值写进 description（不改类型，避开动态 Literal 的兼容坑）。extra=allow：嵌套/未声明参数原样透传。"""
    schema = schema if isinstance(schema, dict) else {}
    fields: dict[str, Any] = {}
    required = set(schema.get("required") or [])
    for key, spec in (schema.get("properties") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        py_type = TYPE_MAP.get(spec.get("type"), Any)
        description = spec.get("description")
        if spec.get("enum"):
            description = f"{description or ''}；可选值：{spec['enum']}".lstrip("；")
        annotated = py_type if (key in required or py_type is Any) else Optional[py_type]
        constraints = {k: v for k, v in (("ge", spec.get("minimum")), ("le", spec.get("maximum"))) if v is not None}
        fields[key] = (annotated, Field(default=... if key in required else spec.get("default", None),
                                       description=description, **constraints))
    return create_model("McpArgs", __config__=ConfigDict(extra="allow"), **fields)


def format_result(result: Any, *, max_chars: int, untrusted_prefix: str) -> str:
    """tools/call 结果 → 文本。只认 text 块，其它类型给占位摘要；structuredContent 追加 JSON；
    isError → 加前缀（不抛，让模型自己判断）；超上限截断并标记；最前面加不可信前缀。"""
    result = result if isinstance(result, dict) else {"content": [{"type": "text", "text": str(result)}]}
    parts: list[str] = []
    for item in result.get("content") or []:
        if isinstance(item, dict):
            parts.append(str(item["text"]) if item.get("type") == "text" and item.get("text") else f"[{item.get('type', '?')} content]")
    if result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    text = "\n".join(parts) or EMPTY_RESULT
    if result.get("isError") is True:
        text = ERROR_PREFIX + text
    if len(text) > max_chars:
        text = text[:max_chars] + TRUNCATED_MARK.format(n=len(text), m=max_chars)
    return f"{untrusted_prefix}\n{text}"
