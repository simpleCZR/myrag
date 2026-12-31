"""McpManager：启动降级、登记/注销、熔断口径、只读重试、_meta 租户（假传输，不碰网络）。"""
import asyncio
import time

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


# ---------- MB-4：后台维护（空闲回收 / 按需重连 / 周期重连） ----------

async def test_idle_session_is_reclaimed_then_lazily_reconnected():
    made = []

    def factory(cfg):
        tp = FakeTransport([tool("search", read_only=True)])
        made.append(tp)
        return tp

    m = McpManager(McpConfig(servers=[server()]), factory)
    await m.start()
    s = m._servers["web"]
    s.session.last_used -= 10 ** 6                 # 假装已空闲很久（不依赖 idle_timeout 的配置下限）
    await m._maintain_one(s)
    assert s.status == "idle" and s.session is None and made[0].closed
    assert tool_registry.names() == ["mcp__web__search"] and not m.is_available("mcp__web__search")  # 工具保留登记
    assert "ok:search" in await m.call_tool("web", "search", {"q": "x"})   # 按需重连
    assert s.status == "ready" and len(made) == 2 and m.is_available("mcp__web__search")
    await m.close()


async def test_maintain_reconnects_unavailable_and_resets_breaker():
    calls = []

    def factory(cfg):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("spawn failed")
        return FakeTransport([tool("search", read_only=True)])

    m = McpManager(McpConfig(servers=[server()]), factory)
    await m.start()
    s = m._servers["web"]
    assert s.status == "unavailable" and tool_registry.names() == []
    s.breaker.record_failure()                     # 旧计数不该带进新会话
    assert s.breaker.snapshot()["samples"] == 1
    await m._maintain_one(s)
    assert s.status == "ready" and m.available_names() == ["mcp__web__search"] and s.breaker.snapshot()["samples"] == 0
    await m.close()


async def test_open_breaker_rebuilds_session():
    made = []

    def factory(cfg):
        tp = FakeTransport([tool("write_note")], fail_times=0 if made else 99)   # 第一个坏，重建后的好
        made.append(tp)
        return tp

    m = McpManager(McpConfig(servers=[server()], breaker_consecutive=2, retry_readonly=0), factory)
    await m.start()
    s = m._servers["web"]
    for _ in range(2):
        await m.call_tool("web", "write_note", {})
    assert s.breaker.state is BreakerState.OPEN
    await m._maintain_one(s)                       # 开路 → 关旧会话、标 unavailable
    assert s.status == "unavailable" and made[0].closed and s.session is None
    await m._maintain_one(s)                       # unavailable → 重连成功 → 熔断清零
    assert s.status == "ready" and len(made) == 2 and s.breaker.state is BreakerState.CLOSED
    assert "ok:write_note" in await m.call_tool("web", "write_note", {})
    await m.close()


async def test_maintain_task_runs_and_close_cancels_it():
    m = make([server()], {"web": FakeTransport([tool("search", read_only=True)])})
    ticks = []

    async def fake_one(s):
        ticks.append(1)
        raise RuntimeError("boom")                  # 单台异常不能弄死循环

    m._maintain_one = fake_one
    m._tick = 0.01                                  # 测试缩短周期（生产值来自 settings）
    await m.start()
    task = m._maintain_task
    assert task is not None
    await asyncio.sleep(0.05)
    assert ticks and not task.done()                # 出错后仍在跑
    await m.close()
    assert task.done() and m._maintain_task is None
