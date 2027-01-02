"""get_principal / refresh 回查用户：角色以库为准，用户不在就 40101。查库函数换成假的，不连库。

同名的 lookup_stub 覆盖 conftest 的 autouse 桩，让真实的 lookup_principal 跑起来；令牌签发是真的。
"""
import uuid
from dataclasses import replace

import jwt
import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import deps
from app.api.errors import ApiError, install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import auth as auth_routes
from app.api.security import Principal, TokenError, issue_token, parse_token
from app.core.config.constants import ErrorCode
from app.core.config.settings import get_settings
from app.core.services.auth import AuthUser

UID = uuid.uuid4()
USER = AuthUser(id=UID, tenant_id="t1", username="alice", password_hash="not-a-real-hash", role="admin")
PRINCIPAL = Principal(user_id=str(UID), tenant_id="t1", role="member")   # 令牌里的角色是旧的
GONE = "用户不存在或已被删除"


@pytest.fixture
def lookup_stub(monkeypatch):
    """覆盖 conftest 的同名桩：只把查库函数换成假的，回查逻辑跑真的。"""
    calls = []

    async def fake_find_user_by_id(*, tenant_id, user_id):
        calls.append((tenant_id, user_id))
        return fake_find_user_by_id.user

    fake_find_user_by_id.user = USER
    fake_find_user_by_id.calls = calls
    monkeypatch.setattr(deps.auth_service, "find_user_by_id", fake_find_user_by_id)
    return fake_find_user_by_id


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(auth_routes.router)

    @app.get("/who")
    async def who(principal: Principal = Depends(deps.get_principal)) -> dict:
        return {"user_id": principal.user_id, "role": principal.role}

    return app


async def get_who(token: str):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.get("/who", headers={"Authorization": f"Bearer {token}"})
    return r.status_code, r.json()


async def post_refresh(token: str):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.post("/api/v1/auth/refresh", json={"refresh_token": token})
    return r.status_code, r.json()


async def test_lookup_takes_role_from_db(lookup_stub):
    out = await deps.lookup_principal(PRINCIPAL)
    assert out == replace(PRINCIPAL, role="admin")
    assert lookup_stub.calls == [("t1", UID)]


async def test_lookup_rejects_deleted_user(lookup_stub):
    lookup_stub.user = None
    with pytest.raises(ApiError) as e:
        await deps.lookup_principal(PRINCIPAL)
    assert (e.value.code, e.value.message) == (ErrorCode.UNAUTHENTICATED, GONE)


async def test_lookup_rejects_non_uuid_sub_without_touching_db(lookup_stub):
    with pytest.raises(ApiError) as e:
        await deps.lookup_principal(Principal(user_id="not-a-uuid", tenant_id="t1", role="admin"))
    assert (e.value.code, e.value.message) == (ErrorCode.UNAUTHENTICATED, GONE)
    assert lookup_stub.calls == []


async def test_get_principal_returns_db_role(lookup_stub):
    status, body = await get_who(issue_token(PRINCIPAL))
    assert status == 200 and body == {"user_id": str(UID), "role": "admin"}


async def test_get_principal_rejects_deleted_user(lookup_stub):
    lookup_stub.user = None
    status, body = await get_who(issue_token(PRINCIPAL))
    assert status == 401 and body == {"code": 40101, "message": GONE, "data": None}


async def test_refresh_takes_role_from_db(lookup_stub):
    refresh = issue_token(replace(PRINCIPAL, token_type="refresh"))
    status, body = await post_refresh(refresh)
    assert status == 200 and parse_token(body["data"]["access_token"]).role == "admin"


async def test_refresh_rejects_deleted_user(lookup_stub):
    lookup_stub.user = None
    refresh = issue_token(replace(PRINCIPAL, token_type="refresh"))
    status, body = await post_refresh(refresh)
    assert status == 401 and body == {"code": 40101, "message": GONE, "data": None}


@pytest.mark.parametrize("role", ["", "boss"])
def test_token_with_invalid_role_is_rejected(role):
    token = issue_token(Principal(user_id=str(UID), tenant_id="t1", role=role))
    with pytest.raises(TokenError, match="role"):
        parse_token(token)


def test_token_without_role_claim_is_rejected():
    secret = get_settings().jwt_secret
    claims = jwt.decode(issue_token(PRINCIPAL), secret, algorithms=["HS256"])
    del claims["role"]
    with pytest.raises(TokenError, match="role"):
        parse_token(jwt.encode(claims, secret, algorithm="HS256"))

