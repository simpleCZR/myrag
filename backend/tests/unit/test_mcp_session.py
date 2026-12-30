"""MCP 会话层（§3.5.8）：握手与版本协商、分页列工具、allowed/denied、_meta、错误二分、超时。假传输，无 IO。"""
import asyncio

import pytest

from app.core.config.settings import McpServerConfig
from app.core.mcp.rpc import JsonRpcError
from app.core.mcp.session import CLIENT_INFO, PROTOCOL_VERSION, McpSession
from app.core.mcp.transport import Transport, TransportError


class FakeTransport(Transport):
    """按方法名给结果：值 / 异常 / 列表（按调用顺序弹出）/ 可调用（收 params）。"""

    def __init__(self, **replies):
        self.replies, self.calls, self.sent, self.closed = replies, [], [], False

    async def start(self):
        pass

    async def request(self, method, params=None):
        self.calls.append((method, params))
        r = self.replies[method]
        if isinstance(r, list):
            r = r.pop(0)
        if callable(r):
            r = r(params)
            if asyncio.iscoroutine(r):
                r = await r
        if isinstance(r, BaseException):
            raise r
        return r

    async def notify(self, method, params=None):
        self.sent.append((method, params))

    async def close(self):
        self.closed = True


def cfg(**kw):
    base = dict(name="web", transport="http", url="http://x/mcp")
    base.update(kw)
    return McpServerConfig(**base)


def session(t, **kw):
    return McpSession(cfg(**kw), t, max_result_chars=1000, untrusted_prefix="P")


def test_start_handshake_and_version_negotiation():
    t = FakeTransport(initialize={"protocolVersion": "2025-03-26", "serverInfo": {"name": "demo", "version": "1"}})
    s = session(t)
    asyncio.run(s.start())
    assert t.calls == [("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO})]
    assert t.sent == [("notifications/initialized", None)]
    assert s.protocol_version == "2025-03-26" and s.server_info["name"] == "demo"
    t2 = FakeTransport(initialize={"protocolVersion": "1999-01-01"})            # 不认识的版本 → 回落到本地最新
    s2 = session(t2)
    asyncio.run(s2.start())
    assert s2.protocol_version == PROTOCOL_VERSION and s2.server_info == {}
    t3 = FakeTransport(initialize="not a dict")
    with pytest.raises(TransportError):
        asyncio.run(session(t3).start())
    assert t3.sent == []                                                       # 握手失败不发 initialized


def test_list_tools_paginates_and_filters():
    t = FakeTransport(**{"tools/list": [
        {"tools": [{"name": "a"}, {"name": "b"}], "nextCursor": "c1"},
        {"tools": [{"name": "c"}, {"name": "a"}, "bad"]},
        {"tools": [{"name": "d"}]},                                            # 多备一页，不该被取
    ]})
    s = session(t, denied_tools=("b",))
    assert [x["name"] for x in asyncio.run(s.list_tools())] == ["a", "c"]
    assert t.calls == [("tools/list", None), ("tools/list", {"cursor": "c1"})] and len(t.replies["tools/list"]) == 1
    assert s.tool_names() == ["a", "c"] and s.tool("b") is None and s.tool("a") == {"name": "a"}
    s2 = session(FakeTransport(**{"tools/list": {"tools": [{"name": "a"}, {"name": "b"}]}}), allowed_tools=("a", "b"), denied_tools=("b",))
    assert asyncio.run(s2.list_tools()) == [{"name": "a"}]                     # denied 优先于 allowed
    with pytest.raises(TransportError):
        asyncio.run(session(FakeTransport(**{"tools/list": {"nope": 1}})).list_tools())


def test_call_tool_formats_and_forwards_meta():
    t = FakeTransport(**{"tools/call": {"content": [{"type": "text", "text": "hi"}], "structuredContent": {"k": 1}}})
    out = asyncio.run(session(t, forward_tenant=True).call_tool("a", {"q": 1}, tenant_id="t1"))
    assert out == 'P\nhi\n{"k": 1}'
    assert t.calls == [("tools/call", {"name": "a", "arguments": {"q": 1}, "_meta": {"tenant_id": "t1"}})]
    t2 = FakeTransport(**{"tools/call": {"content": []}})
    assert asyncio.run(session(t2, forward_tenant=True).call_tool("a", None)).endswith("(空结果)")   # 无 tenant → 无 _meta；None 参数 → {}
    assert t2.calls == [("tools/call", {"name": "a", "arguments": {}})]
    t3 = FakeTransport(**{"tools/call": {}})
    asyncio.run(session(t3, forward_tenant=False).call_tool("a", {}, tenant_id="t1"))                # 不开 forward → 无 _meta
    assert "_meta" not in t3.calls[0][1]


def test_call_tool_error_split_and_timeout():
    out = asyncio.run(session(FakeTransport(**{"tools/call": JsonRpcError(-32601, "nope")})).call_tool("a", {}))
    assert out.startswith("P\n工具调用失败") and "[-32601] nope" in out        # 服务器 error → 文本，不抛
    with pytest.raises(ValueError):
        asyncio.run(session(FakeTransport(**{"tools/call": {}}), denied_tools=("a",)).call_tool("a", {}))   # 不允许 → 抛
    with pytest.raises(TransportError) as ei:                                   # 传输故障 → 原样上抛，cause 保留
        asyncio.run(session(FakeTransport(**{"tools/call": TransportError("gone", cause=OSError(9, "bad fd"))})).call_tool("a", {}))
    assert ei.value.cause is not None and ei.value.cause.errno == 9

    async def slow(params):
        await asyncio.sleep(0.05)
        return {}
    t3 = FakeTransport(**{"tools/call": slow})
    with pytest.raises(TransportError) as ei2:                                  # 超时 → 归为传输故障
        asyncio.run(session(t3, timeout_seconds=0.01).call_tool("a", {}))
    assert "timed out after 0.01s" in str(ei2.value)
    s = session(t3)
    asyncio.run(s.close())
    assert t3.closed
