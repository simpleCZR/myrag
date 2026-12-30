"""JSON-RPC 2.0 线格式（MCP 的所有消息都用它承载）。id 进程内递增；通知不带 id；回复由 parse_reply 校验。"""
from __future__ import annotations

import itertools
from typing import Any

from app.core.mcp.transport import TransportError

_ids = itertools.count(1)


def request(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"jsonrpc": "2.0", "id": next(_ids), "method": method}
    if params is not None:
        out["params"] = params
    return out


def notification(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        out["params"] = params
    return out


class JsonRpcError(Exception):
    """对端在协议里返回的 error 对象：服务器应用层错误，不是传输故障，应作为观测交给模型。"""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code, self.message, self.data = code, message, data


def parse_reply(msg: Any, expected_id: int) -> Any:
    """校验一条回复：必须是 jsonrpc 2.0、id 与请求一致、有 result 或规范的 error。
    帧格式不对 / id 不符 → TransportError；带 error → JsonRpcError；否则返回 result。"""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or msg.get("id") != expected_id:
        raise TransportError(f"malformed reply, expected id {expected_id}: {str(msg)[:200]}")
    if "error" in msg:
        err = msg["error"]
        if not isinstance(err, dict) or "code" not in err or "message" not in err:
            raise TransportError(f"malformed error object: {str(err)[:200]}")
        raise JsonRpcError(err["code"], str(err["message"]), err.get("data"))
    if "result" not in msg:
        raise TransportError(f"reply without result/error: {str(msg)[:200]}")
    return msg["result"]
