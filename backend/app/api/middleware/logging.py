"""访问日志（§2.1 的 logging 中间件）：每个 HTTP 请求记一行，带 request_id。

- 不记 query string、请求头、请求体：里面可能有 token、密码、回链签名。
- 上游传了 X-Request-ID 就沿用，便于网关和服务对账；只收字母数字加 ._- 、最长 64，
  其余一律换新 id，防止构造带换行的值往日志里塞假行。
- 放在最外层：请求内任何一层的日志都能带上同一个 request_id。
"""
from __future__ import annotations

import logging
import re
import time
import uuid

from app.core.logging_setup import clear_request_id, set_request_id

logger = logging.getLogger("access")

SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestLoggingMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":                   # lifespan 等非 HTTP 消息不记
            await self.app(scope, receive, send)
            return

        incoming = next((v.decode("latin-1") for k, v in scope["headers"]
                         if k == b"x-request-id"), "")
        rid = set_request_id(incoming if SAFE_ID.match(incoming) else uuid.uuid4().hex)

        status = 500                                  # 没写出响应头就中断的，按 500 记
        start = time.perf_counter()

        async def send_with_id(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", []).append((b"x-request-id", rid.encode("latin-1")))
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            logger.info("access: %s %s %s %dms", scope["method"], scope["path"],
                        status, (time.perf_counter() - start) * 1000)
            clear_request_id()
