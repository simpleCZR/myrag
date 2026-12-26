"""HTTP 入口：统一响应、四类错误、认证依赖、租户上下文的进出清理。用临时搭的 FastAPI，不连库。"""

import uuid

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import deps
from app.api.errors import ApiError, ApiResponse, install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.security import Principal, issue_token
from app.core.config.constants import ErrorCode
from app.core.db.tenant_ctx import current_tenant

TOKEN = issue_token(Principal(user_id="u1", tenant_id="t1", role="member"))


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)

    @app.get("/who", response_model=ApiResponse)
    async def who(principal: Principal = Depends(deps.get_principal)) -> ApiResponse:
        return ApiResponse(data={"user_id": principal.user_id, "tenant_id": current_tenant()})

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("unexpected")

    return app


async def call(path: str, *, headers: dict | None = None, raise_app_exceptions: bool = True):
    async with AsyncClient(transport=ASGITransport(app=make_app(), raise_app_exceptions=raise_app_exceptions),
                           base_url="http://test") as client:
        r = await client.get(path, headers=headers)
    return r.status_code, r.json()


async def test_health():
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/health")
    assert (r.status_code, r.json()) == (200, {"code": 0, "message": "ok", "data": {"status": "ok"}})


async def test_missing_token_is_40101():
    assert await call("/who") == (401, {"code": 40101, "message": "缺少 Bearer token", "data": None})


async def test_bad_token_is_40101():
    status, body = await call("/who", headers={"Authorization": "Bearer not-a-token"})
    assert status == 401 and body["code"] == 40101


async def test_valid_token_sets_tenant_and_context_is_cleared_after():
    status, body = await call("/who", headers={"Authorization": f"Bearer {TOKEN}"})
    assert status == 200 and body["data"] == {"user_id": "u1", "tenant_id": "t1"}
    with pytest.raises(RuntimeError):          # 请求结束后上下文已清，不会漏给下一个请求
        current_tenant()


async def test_validation_error_is_40001():
    app = make_app()

    @app.get("/kb/{kb_id}")
    async def kb(kb_id: uuid.UUID) -> None: ...

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/kb/not-a-uuid")
    assert r.status_code == 400
    body = r.json()
    assert body["code"] == ErrorCode.BAD_PARAM and "input" not in body["data"][0]


async def test_unknown_route_is_40401():
    status, body = await call("/nope")
    assert status == 404 and body["code"] == ErrorCode.NOT_FOUND


async def test_unhandled_exception_is_50000():
    status, body = await call("/boom", raise_app_exceptions=False)
    assert status == 500 and body == {"code": 50000, "message": "服务器内部错误", "data": None}
