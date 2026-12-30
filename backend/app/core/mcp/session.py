"""MCP 会话层（§3.5.8）：一台服务器一个 McpSession，包住一条 Transport。
协议语义都在这里：initialize 握手 → notifications/initialized → tools/list（分页）→ tools/call。
传输层已用 rpc.parse_reply 校过回复：返回 result；抛 TransportError（连接不可靠）或 JsonRpcError（服务器说不行）。
本层只做三件加法：每次请求套超时（超时算传输故障）、按 allowed/denied 过滤、把结果变成给模型看的文本。"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.core.config.settings import McpServerConfig
from app.core.mcp.rpc import JsonRpcError
from app.core.mcp.tools import format_result
from app.core.mcp.transport import Transport, TransportError

logger = logging.getLogger(__name__)
CLIENT_INFO = {"name": "myrag", "version": "0.1"}
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
PROTOCOL_VERSION = SUPPORTED_VERSIONS[0]
MAX_PAGES = 100


class McpSession:
    """一台服务器的会话。不做串行化：同一会话的并发由上层（manager）的闸控制。"""

    def __init__(self, config: McpServerConfig, transport: Transport, *, max_result_chars: int, untrusted_prefix: str) -> None:
        self.config, self._transport = config, transport
        self._max_chars, self._prefix = max_result_chars, untrusted_prefix
        self.protocol_version = PROTOCOL_VERSION
        self.server_info: dict[str, Any] = {}
        self._tools: dict[str, dict[str, Any]] = {}
        self.last_used = time.monotonic()

    async def start(self) -> None:
        await self._transport.start()
        result = await self._exchange("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO})
        if not isinstance(result, dict):
            raise TransportError(f"malformed initialize result: {str(result)[:200]}")
        version = result.get("protocolVersion")
        self.protocol_version = version if version in SUPPORTED_VERSIONS else PROTOCOL_VERSION
        self.server_info = result["serverInfo"] if isinstance(result.get("serverInfo"), dict) else {}
        await self._transport.notify("notifications/initialized")
        logger.info("mcp[%s] initialized: protocol=%s server=%s", self.config.name, self.protocol_version, self.server_info.get("name"))

    async def close(self) -> None:
        await self._transport.close()

    async def list_tools(self) -> list[dict[str, Any]]:
        """刷新工具表并返回允许的工具原始定义（含 inputSchema）。分页到底；denied 优先于 allowed。"""
        tools: dict[str, dict[str, Any]] = {}
        cursor = None
        for _ in range(MAX_PAGES):
            result = await self._exchange("tools/list", {"cursor": cursor} if cursor else None)
            if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
                raise TransportError(f"malformed tools/list result: {str(result)[:200]}")
            for item in result["tools"]:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    tools[item["name"]] = item
            cursor = result.get("nextCursor")
            if not cursor:
                break
        self._tools = tools
        return [t for n, t in tools.items() if self.allows(n)]

    def allows(self, name: str) -> bool:
        allowed, denied = self.config.allowed_tools, self.config.denied_tools
        return name not in denied and (not allowed or name in allowed)

    def tool_names(self) -> list[str]:
        return [n for n in self._tools if self.allows(n)]

    def tool(self, name: str) -> dict[str, Any] | None:
        return self._tools.get(name) if self.allows(name) else None

    async def call_tool(self, name: str, arguments: dict[str, Any] | None, *, tenant_id: str | None = None) -> str:
        """返回给模型看的文本。服务器的 error → 文本（不抛，让模型判断）；传输故障/超时 → TransportError。"""
        if not self.allows(name):
            raise ValueError(f"tool not allowed on mcp[{self.config.name}]: {name}")
        params: dict[str, Any] = {"name": name, "arguments": arguments or {}}
        if self.config.forward_tenant and tenant_id:
            params["_meta"] = {"tenant_id": tenant_id}           # 仅作服务器侧审计线索，不作鉴权依据
        try:
            result = await self._exchange("tools/call", params)
        except JsonRpcError as exc:
            return f"{self._prefix}\n工具调用失败（服务器返回错误 {exc}）"
        return format_result(result, max_chars=self._max_chars, untrusted_prefix=self._prefix)

    async def _exchange(self, method: str, params: dict[str, Any] | None) -> Any:
        timeout = self.config.timeout_seconds
        self.last_used = time.monotonic()
        try:
            return await asyncio.wait_for(self._transport.request(method, params), timeout)
        except asyncio.TimeoutError:
            raise TransportError(f"mcp[{self.config.name}] {method} timed out after {timeout}s") from None
