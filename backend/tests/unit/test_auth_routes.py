"""认证接口：登录、刷新、refresh token 不能当 access token 用。服务层换成假的，不连库；令牌签发是真的。"""

import uuid
from dataclasses import replace

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import deps
from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import auth as auth_routes
from app.api.security import Principal, TokenError, issue_token, parse_token
from app.core.config.settings import get_settings
from app.core.services.auth import AuthUser

PASSWORD = "secret-pw"
USER = AuthUser(id=uuid.uuid4(), tenant_id="t1", username="alice",
                password_hash="not-a-real-hash", role="admin")
PRINCIPAL = Principal(user_id=str(USER.id), tenant_id="t1", role="admin")
REFRESH = issue_token(replace(PRINCIPAL, token_type="refresh"))


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(auth_routes.router)

    @app.get("/who")
    async def who(principal: Principal = Depends(deps.get_principal)) -> dict:
        return {"user_id": principal.user_id}

    return app


async def post(path: str, payload: dict):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.post(path, json=payload)
    return r.status_code, r.json()


async def test_login_returns_usable_token_pair(monkeypatch):
    async def fake_authenticate(username: str, password: str):
        return USER if (username, password) == ("alice", PASSWORD) else None

    monkeypatch.setattr(auth_routes.auth_service, "authenticate", fake_authenticate)
    status, body = await post("/api/v1/auth/login", {"username": "alice", "password": PASSWORD})
    assert status == 200
    data = body["data"]
    assert parse_token(data["access_token"]) == PRINCIPAL
    assert parse_token(data["refresh_token"], expected_type="refresh") == replace(PRINCIPAL, token_type="refresh")
    assert data["expires_in"] == get_settings().jwt_expire_minutes * 60
    assert data["user"] == {"id": str(USER.id), "username": "alice", "role": "admin", "tenant_id": "t1"}


async def test_login_failure_does_not_say_which_is_wrong(monkeypatch):
    async def fake_authenticate(username: str, password: str):
        return None

    monkeypatch.setattr(auth_routes.auth_service, "authenticate", fake_authenticate)
    status, body = await post("/api/v1/auth/login", {"username": "alice", "password": PASSWORD})
    assert status == 401 and body == {"code": 40101, "message": "用户名或密码错误", "data": None}


async def test_login_missing_field_is_40001():
    status, body = await post("/api/v1/auth/login", {"username": "alice"})
    assert status == 400 and body["code"] == 40001


async def test_refresh_returns_access_token():
    status, body = await post("/api/v1/auth/refresh", {"refresh_token": REFRESH})
    assert status == 200
    assert parse_token(body["data"]["access_token"]) == PRINCIPAL
    assert body["data"]["expires_in"] == get_settings().jwt_expire_minutes * 60


async def test_refresh_rejects_access_token():
    status, body = await post("/api/v1/auth/refresh", {"refresh_token": issue_token(PRINCIPAL)})
    assert status == 401 and body["code"] == 40101


async def test_refresh_rejects_expired_token():
    expired = issue_token(replace(PRINCIPAL, token_type="refresh"), minutes=-1)
    status, body = await post("/api/v1/auth/refresh", {"refresh_token": expired})
    assert status == 401 and body["code"] == 40101


async def test_refresh_token_cannot_call_protected_route():
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.get("/who", headers={"Authorization": f"Bearer {REFRESH}"})
    assert r.status_code == 401 and r.json()["code"] == 40101


def test_refresh_token_is_not_accepted_as_access():
    with pytest.raises(TokenError):
        parse_token(REFRESH)
