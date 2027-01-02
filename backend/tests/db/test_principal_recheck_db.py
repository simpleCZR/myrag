"""真实回查：令牌里的用户要还在库里，角色以库为准（需要 PG 运行，迁移 d4f7a9c2e6b1 已执行）。

同名的 lookup_stub 覆盖 conftest 的 autouse 桩，get_principal / refresh 真的走 app_find_user_by_id。
只动测试专用租户 hitl-own-recheck 下的用户；清数据用超级用户连接。
"""
import uuid

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api import deps
from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import auth as auth_routes
from app.api.security import Principal, issue_token, parse_token
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.tenant_ctx import clear_tenant
from app.core.services import auth as auth_service

TENANT = "hitl-own-recheck"
PASSWORD = "correct horse battery"
GONE = "用户不存在或已被删除"


async def _admin_exec(sql: str, params: dict) -> None:
    """超级用户连接执行一条语句：users 表上是强制行级安全策略，应用账号不设租户看不到也删不掉。"""
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text(sql), params)
    finally:
        await engine.dispose()


@pytest.fixture
def lookup_stub():
    """覆盖 conftest 的 autouse 桩，这里不打桩：要的就是真实回查。"""
    return None


@pytest.fixture
async def db():
    """应用引擎的连接池是进程级的，整个测试在同一个事件循环里，交给 pytest-asyncio，不手调 asyncio.run。"""
    await _admin_exec("delete from users where tenant_id = :t", {"t": TENANT})
    init_engine()
    yield
    clear_tenant()
    await dispose_engine()
    await _admin_exec("delete from users where tenant_id = :t", {"t": TENANT})


async def _new_user(role: str):
    return await auth_service.create_user(
        tenant_id=TENANT, username=f"hitl-own-{uuid.uuid4().hex[:8]}", password=PASSWORD, role=role)


async def _set_role(user_id, role: str) -> None:
    await _admin_exec("update users set role = :r where tenant_id = :t and id = :i", {"r": role, "t": TENANT, "i": user_id})


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(auth_routes.router)

    @app.get("/who")
    async def who(principal: Principal = Depends(deps.get_principal)) -> dict:
        return {"user_id": principal.user_id, "role": principal.role}

    return app


async def _get_who(token: str):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.get("/who", headers={"Authorization": f"Bearer {token}"})
    return r.status_code, r.json()


async def _post_refresh(token: str):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.post("/api/v1/auth/refresh", json={"refresh_token": token})
    return r.status_code, r.json()


async def test_live_user_passes_and_role_follows_db(db):
    user_id = await _new_user("member")
    token = issue_token(Principal(user_id=str(user_id), tenant_id=TENANT, role="member"))
    status, body = await _get_who(token)
    assert status == 200 and body == {"user_id": str(user_id), "role": "member"}

    # 库里改成 admin，同一个 access token 立刻按 admin 走
    await _set_role(user_id, "admin")
    status, body = await _get_who(token)
    assert status == 200 and body["role"] == "admin"


async def test_deleted_user_is_40101(db):
    user_id = await _new_user("member")
    token = issue_token(Principal(user_id=str(user_id), tenant_id=TENANT, role="member"))
    await _admin_exec("delete from users where tenant_id = :t", {"t": TENANT})
    status, body = await _get_who(token)
    assert status == 401 and body == {"code": 40101, "message": GONE, "data": None}


async def test_tenant_mismatch_is_40101(db):
    user_id = await _new_user("member")
    # 令牌里的 tenant_id 换掉：库函数按 (tenant_id, id) 查，查不到
    token = issue_token(Principal(user_id=str(user_id), tenant_id="hitl-own-other", role="member"))
    status, body = await _get_who(token)
    assert status == 401 and body["code"] == 40101


async def test_refresh_takes_role_from_db(db):
    user_id = await _new_user("member")
    await _set_role(user_id, "admin")
    refresh = issue_token(Principal(user_id=str(user_id), tenant_id=TENANT, role="member", token_type="refresh"))
    status, body = await _post_refresh(refresh)
    assert status == 200 and parse_token(body["data"]["access_token"]).role == "admin"


async def test_refresh_rejects_deleted_user(db):
    user_id = await _new_user("member")
    refresh = issue_token(Principal(user_id=str(user_id), tenant_id=TENANT, role="member", token_type="refresh"))
    await _admin_exec("delete from users where tenant_id = :t", {"t": TENANT})
    status, body = await _post_refresh(refresh)
    assert status == 401 and body == {"code": 40101, "message": GONE, "data": None}

