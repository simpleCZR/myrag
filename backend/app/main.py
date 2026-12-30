"""应用入口。健康检查不需要认证，供容器 healthcheck 用；业务路由挂 /api/v1，从认证那一步起加。"""

from __future__ import annotations

import asyncio
import sys

from fastapi import FastAPI

from app.api.errors import ApiResponse, install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes.auth import router as auth_router
from app.api.routes.kb import router as kb_router
from app.lifespan import lifespan
from app.core.mcp.builtin import register_builtin_tools
from app.api.routes.documents import router as documents_router
from app.api.middleware.logging import RequestLoggingMiddleware
from app.api.routes.chat import router as chat_router       # 和其他 router 的 import 放一起
from app.api.routes.sessions import router as sessions_router  # 和其他 router 的 import 放一起

if sys.platform == "win32":   # psycopg 异步（Agent checkpoint）在 Windows 上要求 Selector 循环；Linux 用 uvloop 不受影响
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

def create_app() -> FastAPI:
    app = FastAPI(title="rag-backend", lifespan=lifespan)
    app.add_middleware(TenantContextMiddleware)
    app.add_middleware(RequestLoggingMiddleware)       # 后加的在外层：要包住里面所有层
    register_builtin_tools()     # 内置工具登记：纯内存、幂等，和路由一样属于装配
    install_error_handlers(app)
    app.include_router(auth_router)
    app.include_router(kb_router)
    app.include_router(documents_router)
    app.include_router(chat_router)       # 放在 include_router(documents_router) 后面
    app.include_router(sessions_router)     # 放在 include_router(chat_router) 后面

    @app.get("/health", response_model=ApiResponse)
    async def health() -> ApiResponse:
        """进程活着即 ok。数据库等依赖的状态进管理接口，不放在这里。"""
        return ApiResponse(data={"status": "ok"})

    return app


app = create_app()
