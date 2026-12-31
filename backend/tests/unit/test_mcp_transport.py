"""MB-4 传输层测试：stdio 用 python -c 假服务器（不依赖外部程序、不碰网络）；http 用 httpx.MockTransport。"""
from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from types import SimpleNamespace

import httpx
import pytest

from app.core.config.settings import McpServerConfig
from app.core.mcp.rpc import JsonRpcError
from app.core.mcp.transport import HttpTransport, StdioTransport, TransportError, build_transport

FAKE_SERVER = textwrap.dedent('''
    import json, os, sys
    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n"); sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        m = json.loads(line)
        if "id" not in m:
            send({"jsonrpc": "2.0", "method": "notifications/echo", "params": m.get("params")}); continue
        method = m.get("method")
        if method == "fail":
            send({"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32000, "message": "boom"}}); continue
        if method == "crash": sys.exit(3)
        if method == "hang": continue
        if method == "echo": result = {"echo": m.get("params")}
        elif method == "env": result = {"keys": sorted(os.environ)}
        elif method == "tools/list": result = {"tools": [{"name": "t1", "inputSchema": {"type": "object"}}]}
        else: result = {}
        send({"jsonrpc": "2.0", "id": m["id"], "result": result})
''')


def stdio_cfg(**kw) -> McpServerConfig:
    base = dict(name="s", transport="stdio", command=sys.executable, args=("-c", FAKE_SERVER), env_passthrough=("PATH", "MYRAG_TEST_X"))
    base.update(kw)
    return McpServerConfig(**base)


def http_cfg(**kw) -> McpServerConfig:
    base = dict(name="h", transport="http", url="https://mcp.test/api", token_env="MYRAG_TEST_TOKEN")
    base.update(kw)
    return McpServerConfig(**base)


def http_transport(monkeypatch, handler) -> HttpTransport:
    monkeypatch.setenv("MYRAG_TEST_TOKEN", "tok-1")
    return HttpTransport(http_cfg(), client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


# ---------- stdio ----------

async def test_stdio_request_notify_close_idempotent():
    t = StdioTransport(stdio_cfg())
    await t.start()
    await t.start()                                                  # start 幂等
    assert await t.request("echo", {"a": 1}) == {"echo": {"a": 1}}
    await t.notify("ping")                                            # 服务器回通知 → 读线程只记 debug
    assert await t.request("tools/list") == {"tools": [{"name": "t1", "inputSchema": {"type": "object"}}]}
    await t.close()
    await t.close()                                                   # close 幂等
    with pytest.raises(TransportError):
        await t.request("echo")


async def test_stdio_server_error_is_jsonrpc_error():
    t = StdioTransport(stdio_cfg())
    await t.start()
    with pytest.raises(JsonRpcError) as ei:
        await t.request("fail")
    assert ei.value.code == -32000 and ei.value.message == "boom"
    await t.close()


async def test_stdio_exit_fails_pending_request():
    t = StdioTransport(stdio_cfg())
    await t.start()
    with pytest.raises(TransportError):
        await t.request("crash")
    with pytest.raises(TransportError):
        await t.request("echo")                                        # 对端已退出
    await t.close()


async def test_stdio_close_fails_pending_and_is_idempotent():
    t = StdioTransport(stdio_cfg())
    await t.start()
    task = asyncio.create_task(t.request("hang"))
    await asyncio.sleep(0.3)
    assert not task.done()
    await t.close()
    with pytest.raises(TransportError):
        await task                                                    # 挂起中的请求在 close 时失败
    await t.close()


async def test_stdio_env_is_whitelist(monkeypatch):
    monkeypatch.setenv("MYRAG_TEST_X", "1")
    monkeypatch.setenv("MYRAG_SECRET_X", "leak")
    t = StdioTransport(stdio_cfg())
    await t.start()
    keys = (await t.request("env"))["keys"]
    assert "MYRAG_TEST_X" in keys
    assert "MYRAG_SECRET_X" not in keys
    await t.close()


async def test_stdio_start_failure():
    t = StdioTransport(stdio_cfg(command="definitely-missing-mcp-exe-xyz"))
    with pytest.raises(TransportError):
        await t.start()


# ---------- http ----------

async def test_http_json_roundtrip_token_session_id_and_delete(monkeypatch):
    seen: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, dict(request.headers)))
        if request.method == "DELETE":
            return httpx.Response(200)
        msg = json.loads(request.content)
        if "id" not in msg:
            return httpx.Response(202)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": {"echo": msg["params"]}}, headers={"mcp-session-id": "sess-1"})

    t = http_transport(monkeypatch, handler)
    await t.start()
    assert await t.request("echo", {"a": 1}) == {"echo": {"a": 1}}
    await t.notify("ping")
    await t.close()
    assert seen[0][0] == "POST" and seen[0][1]["authorization"] == "Bearer tok-1"
    assert seen[0][1]["accept"].startswith("application/json")
    assert seen[1][1]["mcp-session-id"] == "sess-1"                 # 回带
    assert seen[-1][0] == "DELETE" and seen[-1][1]["mcp-session-id"] == "sess-1"


async def test_http_sse_picks_matching_reply(monkeypatch):
    sse = (
        'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress","params":{}}\n\n'
        'event: message\ndata: {"jsonrpc":"2.0","id":REQID,"result":{"ok":true}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        msg = json.loads(request.content)
        return httpx.Response(200, text=sse.replace("REQID", str(msg["id"])), headers={"content-type": "text/event-stream"})

    t = http_transport(monkeypatch, handler)
    await t.start()
    assert await t.request("x") == {"ok": True}
    await t.close()


async def test_http_404_and_5xx_are_transport_errors(monkeypatch):
    replies = [httpx.Response(404), httpx.Response(500, text="boom")]
    t = http_transport(monkeypatch, lambda request: replies.pop(0))
    await t.start()
    with pytest.raises(TransportError):
        await t.request("x")
    with pytest.raises(TransportError):
        await t.request("x")
    await t.close()


async def test_http_token_missing_fails_closed(monkeypatch):
    monkeypatch.delenv("MYRAG_TEST_TOKEN", raising=False)
    t = HttpTransport(http_cfg(), client=httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))))
    with pytest.raises(TransportError):
        await t.start()
    await t.close()


# ---------- build_transport ----------

def test_build_transport_dispatch():
    assert isinstance(build_transport(stdio_cfg()), StdioTransport)
    assert isinstance(build_transport(http_cfg()), HttpTransport)
    with pytest.raises(TransportError):
        build_transport(SimpleNamespace(name="x", transport="grpc"))
