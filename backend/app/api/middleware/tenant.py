"""每个请求进出各清一次租户上下文：上一个请求的租户不会漏给下一个，出错提前返回的请求也一样。"""
from __future__ import annotations

from app.core.db.tenant_ctx import clear_tenant


class TenantContextMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":                  # lifespan 等非 HTTP 消息直接放行
            await self.app(scope, receive, send)
            return
        clear_tenant()
        try:
            await self.app(scope, receive, send)
        finally:
            clear_tenant()
