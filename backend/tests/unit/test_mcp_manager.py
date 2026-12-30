"""McpManager：启动降级、登记/注销、熔断口径、只读重试、_meta 租户（假传输，不碰网络）。"""
import asyncio

import pytest

from app.core.config.settings import McpConfig, McpServerConfig
from app.core.mcp import tool_registry
from app.core.mcp.breaker import BreakerState
from app.core.mcp.manager import McpManager
from app.core.mcp.session import PROTOCOL_VERSION
from app.core.mcp.transport import TransportError

PREFIX = McpConfig(servers=[]).untrusted_prefix


def tool(name, *, read_only=None):
    t = {"name": name, "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}}
    if read_only is not None:
        t["annotations"] = {"readOnlyHint": read_only}
    return t


class FakeTransport:
    """按 method 回放；fail_times > 0 时 tools/call 抛 TransportError。"""

    def __init__(self, tools, *, fail_times=0):
        self.tools, self.fail_times, self.calls, self.closed = tools, fail_times, [], False

    async def start(self):
        pass

    async def request(self, method, params=None):
        self.calls.append((method, params))
        if method == "tools/call" and self.fail_times > 0:
            self.fail_times -= 1
            raise TransportError("pipe broken")
        if method == "initialize":
            result = {"protocolVersion": PROTOCOL_VERSION, "serverInfo": {"name": "fake"}}
        elif method == "tools/list":
            result = {"tools": self.tools}
        else:
            result = {"content": [{"type": "text", "text": "ok:" + params["name"]}]}
        return result  # Transport 契约：request 返回 JSON-RPC 的 result，信封校验在真实传输里

    async def notify(self, method, params=None):
        pass

    async def close(self):
        self.closed = True

    def methods(self):
        return [m for m, _ in self.calls]

    def last_params(self):
        return next(p for m, p in reversed(self.calls) if m == "tools/call")


def server(name="web", **kw):
    return McpServerConfig(name=name, transport="stdio", command="fake", enabled=kw.pop("enabled", True), **kw)


def make(servers, transports, **kw):
    """transports：server 名 → FakeTransport，或异常实例（工厂抛出）。"""

    def factory(cfg):
        t = transports[cfg.name]
        if isinstance(t, Exception):
            raise t
        return t

    return McpManager(McpConfig(servers=servers, **kw), factory)


@pytest.fixture(autouse=True)
def _registry():
    tool_registry.reset_for_test()
    yield
    tool_registry.reset_for_test()


async def test_empty_and_disabled_are_noop():
    seen = []
    m = McpManager(McpConfig(servers=[]), lambda c: seen.append(c))
    await m.start()
    assert m.snapshot() == [] and tool_registry.names() == []
    m = McpManager(McpConfig(servers=[server(enabled=False)]), lambda c: seen.append(c))
    await m.start()
    assert m.snapshot()[0]["status"] == "disabled" and seen == []
    await m.close()


async def test_start_registers_and_calls():
    tp = FakeTransport([tool("search", read_only=True), tool("write_note")])
    m = make([server()], {"web": tp})
    await m.start()
    snap = m.snapshot()
    assert snap[0]["status"] == "ready" and snap[0]["tools"] == 2
    assert tool_registry.names() == ["mcp__web__search", "mcp__web__write_note"]
    assert tool_registry.meta("mcp__web__search").mcp is True
    assert not tool_registry.is_write("mcp__web__search") and tool_registry.is_write("mcp__web__write_note")
    out = await tool_registry.get("mcp__web__search").ainvoke({"q": "x"})
    assert out.startswith(PREFIX) and "ok:search" in out and tp.methods()[-1] == "tools/call"
    assert m.is_available("mcp__web__search") and not m.is_available("knowledge_search")
    assert snap[0]["breaker"]["state"] == BreakerState.CLOSED
    await m.start()  # 幂等
    await m.close()
    assert tool_registry.names() == [] and tp.closed and m.snapshot()[0]["status"] == "closed"
    assert not m.is_available("mcp__web__search")
    await m.close()  # 幂等


async def test_transport_failure_trips_breaker():
    tp = FakeTransport([tool("write_note")], fail_times=99)
    m = make([server()], {"web": tp}, breaker_consecutive=2, retry_readonly=0)
    await m.start()
    for _ in range(2):
        out = await m.call_tool("web", "write_note", {})
        assert "传输失败" in out
    out = await m.call_tool("web", "write_note", {})
    assert "熔断器开路" in out and not m.is_available("mcp__web__write_note")
    assert tp.methods().count("tools/call") == 2  # 开路后不再发请求
    await m.close()


async def test_readonly_retries_once():
    tp = FakeTransport([tool("search", read_only=True)], fail_times=1)
    m = make([server()], {"web": tp}, retry_readonly=1)
    await m.start()
    out = await m.call_tool("web", "search", {"q": "x"})
    assert "ok:search" in out and tp.methods().count("tools/call") == 2
    assert m.snapshot()[0]["breaker"]["state"] == BreakerState.CLOSED
    await m.close()


async def test_startup_failure_degrades_only_that_server():
    good = FakeTransport([tool("search", read_only=True)])
    m = make([server("bad"), server("good")], {"bad": RuntimeError("spawn failed"), "good": good})
    await m.start()
    snap = {x["name"]: x for x in m.snapshot()}
    assert snap["bad"]["status"] == "unavailable" and "RuntimeError" in snap["bad"]["error"]
    assert snap["good"]["status"] == "ready" and tool_registry.names() == ["mcp__good__search"]
    assert m.available_names() == ["mcp__good__search"]
    await m.close()


async def test_connect_timeout_is_degrade():
    class Slow(FakeTransport):
        async def start(self):
            await asyncio.sleep(10)

    tp = Slow([tool("search", read_only=True)])
    m = make([server(connect_timeout_seconds=0.01)], {"web": tp})
    await m.start()
    snap = m.snapshot()[0]
    assert snap["status"] == "unavailable" and "TimeoutError" in snap["error"]
    assert tool_registry.names() == [] and tp.closed
    await m.close()


async def test_forward_tenant_meta():
    tp = FakeTransport([tool("search", read_only=True)])
    m = make([server(forward_tenant=True)], {"web": tp}, )
    m._tenant = lambda: "t1"
    await m.start()
    await m.call_tool("web", "search", {"q": "x"})
    assert tp.last_params()["_meta"] == {"tenant_id": "t1"}
    await m.close()
    tp2 = FakeTransport([tool("search", read_only=True)])
    m2 = make([server(forward_tenant=False)], {"web": tp2})
    m2._tenant = lambda: "t1"
    await m2.start()
    await m2.call_tool("web", "search", {"q": "x"})
    assert "_meta" not in tp2.last_params()
    await m2.close()
    tp3 = FakeTransport([tool("search", read_only=True)])
    m3 = make([server(forward_tenant=True)], {"web": tp3})
    m3._tenant = lambda: (_ for _ in ()).throw(RuntimeError("no tenant"))
    await m3.start()
    assert "ok:search" in await m3.call_tool("web", "search", {"q": "x"}) and "_meta" not in tp3.last_params()
    await m3.close()
