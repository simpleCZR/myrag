"""MCP 工具形变层（§3.5.8）：命名、inputSchema→模型、结果格式化。纯函数，无 IO。"""
import pytest
from pydantic import ValidationError

from app.core.mcp.tools import EMPTY_RESULT, ERROR_PREFIX, TRUNCATED_MARK, format_result, parse_tool_name, schema_to_model, tool_name


def test_tool_name_roundtrip_and_rejects():
    assert tool_name("web", "search") == "mcp__web__search"
    assert parse_tool_name("mcp__web__search") == ("web", "search")
    for bad in ("knowledge_search", "mcp__web", "mcp__web__search__x", "mcp____search", "x__web__search"):
        assert parse_tool_name(bad) is None


def test_schema_to_model_types_required_optional_and_constraints():
    Model = schema_to_model({"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "检索词"},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
        "ratio": {"type": "number"}, "flag": {"type": "boolean"}, "tags": {"type": "array"},
        "mode": {"type": "string", "enum": ["fast", "deep"]}, "blob": {"type": "object"}}})
    s = Model.model_json_schema()
    assert s["required"] == ["query"] and s["additionalProperties"] is True
    props = s["properties"]
    assert props["query"]["description"] == "检索词"
    tk = props["top_k"]                                     # Optional[int] 在 JSON schema 里是 anyOf[integer, null]：数值约束在 anyOf[0]
    inner = tk.get("anyOf", [tk])[0]
    assert inner.get("minimum") == 1 and inner.get("maximum") == 20 and tk.get("default") == 5
    assert "可选值：['fast', 'deep']" in props["mode"]["description"]
    m = Model(query="q", top_k=7, extra=1)                    # 未声明参数原样透传
    assert m.top_k == 7 and m.model_dump()["extra"] == 1
    assert Model(query="q").top_k == 5 and Model(query="q").ratio is None   # 可选字段缺省
    with pytest.raises(ValidationError):
        Model(top_k=3)                                            # 缺必填
    with pytest.raises(ValidationError):
        Model(query="q", top_k=99)                                # 越 maximum
    with pytest.raises(ValidationError):
        Model(query="q", top_k=0)                                 # 越 minimum（行为级证据）
    assert schema_to_model(None).model_json_schema()["additionalProperties"] is True   # 无 schema → 任意参数


def test_format_result_joins_text_and_marks_errors():
    out = format_result({"content": [{"type": "text", "text": "a"}, {"type": "image", "data": "x"},
                                     {"type": "text", "text": "b"}], "structuredContent": {"k": 1}},
                        max_chars=1000, untrusted_prefix="P")
    assert out.startswith("P\n") and "a\n[image content]\nb\n{\"k\": 1}" in out
    bad = format_result({"content": [{"type": "text", "text": "boom"}], "isError": True}, max_chars=1000, untrusted_prefix="P")
    assert bad.startswith("P\n" + ERROR_PREFIX + "boom")
    assert format_result({"content": []}, max_chars=1000, untrusted_prefix="P").endswith(EMPTY_RESULT)
    assert format_result("raw", max_chars=1000, untrusted_prefix="P").endswith("raw")      # 非 dict 结果包成 text


def test_format_result_truncates_with_mark():
    out = format_result({"content": [{"type": "text", "text": "x" * 50}]}, max_chars=20, untrusted_prefix="P")
    body = out.split("\n", 1)[1]
    assert body.startswith("x" * 20 + TRUNCATED_MARK.format(n=50, m=20))
    assert len(format_result({"content": [{"type": "text", "text": "x" * 50}]}, max_chars=1000, untrusted_prefix="P")) == 2 + 50
