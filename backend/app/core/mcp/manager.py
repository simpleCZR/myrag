"""MCP 客户端管理器（§3.5.8）：每个 MCP 服务 = 会话 + 熔断器 + 并发闸；负责启动、工具登记、调用、关闭。

约定：
- 只处理 enabled=True 的服务；servers 为空时本模块不做任何事（不建任务、不登记）。
- 启动期任何单服务失败只降级：记 warning、标 unavailable，不拒绝进程启动。
- 同一会话的调用用 asyncio.Lock 串行（McpSession 自身不做串行化）。
- 熔断口径：传输层故障（TransportError）计失败；服务器应用层错误（JsonRpcError、isError 文本）不计——对端活着。
- 读写属性用 tool_registry.infer_side_effect(全名, annotations)：readOnlyHint 优先，拿不准按写。
- 开路期间工具仍在注册表里；给模型选工具时用 is_available() 过滤（agent 层接入）。
- 非线程安全：所有方法须在同一事件循环内调用。
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import StructuredTool

from app.core.config.settings import McpConfig, McpServerConfig
from app.core.mcp import tool_registry
from app.core.mcp.breaker import BreakerConfig, BreakerOpen, BreakerState, CircuitBreaker
from app.core.mcp.session import McpSession
from app.core.mcp.tools import schema_to_model, tool_name
from app.core.mcp.transport import Transport, TransportError

logger = logging.getLogger(__name__)

UNAVAILABLE_TEXT = "外部工具暂时不可用（熔断器开路，{retry}），请稍后再试或改用其他工具。"
FAULT_TEXT = "外部工具调用失败：{err}。"
CLOSE_TIMEOUT = 5.0


@dataclass
class _Server:
    config: McpServerConfig
    breaker: CircuitBreaker
    status: str  # disabled | pending | ready | unavailable | closed
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    session: McpSession | None = None
    registered: list[str] = field(default_factory=list)
    read_only: dict[str, bool] = field(default_factory=dict)  # 服务器原始工具名 → 是否只读
    error: str = ""


class McpManager:
    def __init__(self, mcp: McpConfig, transport_factory: Callable[[McpServerConfig], Transport], *,
                 clock: Callable[[], float] | None = None,
                 tenant_provider: Callable[[], str | None] | None = None) -> None:
        self._mcp = mcp
        self._factory = transport_factory
        self._tenant = tenant_provider
        self._servers: dict[str, _Server] = {}
        self._by_tool: dict[str, str] = {}  # 工具全名 → server 名
        self._started = False
        breaker_cfg = BreakerConfig(window=mcp.breaker_window, min_calls=max(1, mcp.breaker_window // 2),
                                    fail_rate=mcp.breaker_failure_rate, consecutive=mcp.breaker_consecutive,
                                    open_seconds=mcp.breaker_open_seconds)
        for cfg in mcp.servers:
            if cfg.name in self._servers:
                raise ValueError(f"duplicate mcp server name: {cfg.name}")
            self._servers[cfg.name] = _Server(config=cfg, breaker=CircuitBreaker(cfg.name, breaker_cfg, clock or time.monotonic),
                                               status="pending" if cfg.enabled else "disabled")

    async def start(self) -> None:
        """幂等。握手失败只降级：status=unavailable。"""
        if self._started:
            return
        self._started = True
        pending = [s for s in self._servers.values() if s.config.enabled]
        if pending:
            await asyncio.gather(*(self._connect(s) for s in pending))

    async def _connect(self, s: _Server) -> None:
        cfg = s.config
        try:
            await asyncio.wait_for(self._connect_locked(s), cfg.connect_timeout_seconds)
        except Exception as e:  # noqa: BLE001 —— 启动期降级：任何异常都不拒绝启动
            s.error = f"{type(e).__name__}: {e}"[:200]
            s.status = "unavailable"
            logger.warning("mcp[%s] unavailable: %s", cfg.name, s.error)
            await self._close_session(s)

    async def _connect_locked(self, s: _Server) -> None:
        cfg = s.config
        session = McpSession(cfg, self._factory(cfg), max_result_chars=self._mcp.max_result_chars,
                            untrusted_prefix=self._mcp.untrusted_prefix)
        s.session = session  # 先挂上：启动失败时 _close_session 才能关掉半开的传输
        async with s.lock:
            await session.start()
            tools = await session.list_tools()
        registered: list[str] = []
        try:
            for t in tools:
                full = tool_name(cfg.name, t["name"])
                side = tool_registry.infer_side_effect(full, t.get("annotations"))
                tool = StructuredTool.from_function(coroutine=self._make_invoker(s, t["name"]), name=full,
                                                   description=str(t.get("description") or full),
                                                   args_schema=schema_to_model(t.get("inputSchema")))
                tool_registry.register(tool, side_effect=side, mcp=True)
                registered.append(full)
                self._by_tool[full] = cfg.name
                s.read_only[t["name"]] = not side
        except Exception:
            for n in registered:
                tool_registry.unregister(n)
                self._by_tool.pop(n, None)
            raise
        s.registered, s.status = registered, "ready"
        logger.info("mcp[%s] ready: %d tools", cfg.name, len(registered))

    def _make_invoker(self, s: _Server, tool: str) -> Callable[..., Any]:
        async def invoke(**kwargs: Any) -> str:  # StructuredTool 按 args_schema 校验后以关键字调用
            return await self.call_tool(s.config.name, tool, kwargs)
        return invoke

    async def call_tool(self, server: str, tool: str, arguments: dict[str, Any], *,
                        tenant_id: str | None = None) -> str:
        """失败一律当文本返回给模型；只有传输层故障计熔断。"""
        s = self._servers.get(server)
        if s is None or s.session is None:
            return f"外部工具 {tool_name(server, tool)} 不可用：{(s.error if s else '') or '未连接'}"
        try:
            s.breaker.before_call()
        except BreakerOpen as e:
            retry = f"{e.retry_in:.0f} 秒后可重试" if e.retry_in is not None else "探测并发已满"
            return UNAVAILABLE_TEXT.format(retry=retry)
        tenant = tenant_id
        if tenant is None and s.config.forward_tenant and self._tenant is not None:
            try:
                tenant = self._tenant()
            except Exception:  # noqa: BLE001 —— 未登录等：不带租户，由 session 决定
                tenant = None
        attempts = 1 + (self._mcp.retry_readonly if s.read_only.get(tool) else 0)
        async with s.lock:
            for i in range(attempts):
                try:
                    text = await s.session.call_tool(tool, arguments, tenant_id=tenant)
                except TransportError as e:
                    s.breaker.record_failure()
                    if i + 1 < attempts:
                        continue
                    return FAULT_TEXT.format(err=f"传输失败（{str(e)[:200]}）")
                s.breaker.record_success()
                return text
        return FAULT_TEXT.format(err="未知")

    def is_available(self, full_name: str) -> bool:
        server = self._by_tool.get(full_name)
        if server is None:
            return False
        s = self._servers[server]
        return s.session is not None and s.breaker.state is not BreakerState.OPEN

    def available_names(self) -> list[str]:
        return [n for n in self._by_tool if self.is_available(n)]

    def snapshot(self) -> list[dict[str, Any]]:
        return [{"name": s.config.name, "status": s.status, "tools": len(s.registered),
                  "breaker": s.breaker.snapshot(), "error": s.error} for s in self._servers.values()]

    async def _close_session(self, s: _Server) -> None:
        session, s.session = s.session, None
        if session is None:
            return
        try:
            async with s.lock:
                await asyncio.wait_for(session.close(), CLOSE_TIMEOUT)
        except Exception as e:  # noqa: BLE001 —— 关闭期吞掉并记录
            logger.warning("mcp[%s] close failed: %s", s.config.name, e)

    async def close(self) -> None:
        """幂等。逆序关闭；只注销自己登记过的名字。"""
        for s in reversed(list(self._servers.values())):
            await self._close_session(s)
            for n in s.registered:
                tool_registry.unregister(n)
                self._by_tool.pop(n, None)
            s.registered = []
            if s.status != "disabled":
                s.status = "closed"
        self._started = False
