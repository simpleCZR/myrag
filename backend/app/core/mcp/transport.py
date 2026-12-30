"""MCP 传输层（§3.5.8）：把"发一条 JSON-RPC、收一条回复"抽象成四个动作；会话层不关心对面是 HTTP 还是子进程。

- 这里没有协议语义：initialize / tools/list / tools/call 属于会话层（session.py），传输只搬消息。
- 一切故障统一抛 TransportError（连不上、已关闭、对端退出、读写失败、回复帧格式不对），
  对端在协议里返回的 error 对象则抛 JsonRpcError（rpc.py）——会话层据此区分"重连"和"把错误交给模型"。
- stdio 不用 asyncio 子进程：main.py 在 Windows 用 Selector 循环，create_subprocess_exec 在其上抛 NotImplementedError（MB-1b 实测）；
  StdioTransport 用 Popen + 读线程 + run_in_executor，两种循环策略下行为一致。真实传输在 MB-4 落地，本步只有抽象。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class TransportError(RuntimeError):
    """传输故障：与业务无关，调用方按"连接不可靠"处理（重连 / 标失效 / 计入熔断）。"""

    def __init__(self, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class Transport(ABC):
    """一条到单个 MCP 服务器的连接。request 必须等到带匹配 id 的回复再返回；notify 发完即返回。
    start 幂等；close 幂等且可重复调用。"""

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any: ...

    @abstractmethod
    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...
