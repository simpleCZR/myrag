"""kb 接口（需要 PG 运行）：建库固化模型版本、按租户隔离、重名拒绝、只读角色不能建。"""

import uuid

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import kb as kb_routes
from app.api.security import Principal, issue_token
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.tenant_ctx import clear_tenant

TENANTS = ("kb-t1", "kb-t2")
MODEL_VER = "fake-v9"


def _auth(tenant: str, role: str = "admin") -> dict:
    token = issue_token(Principal(user_id="u", tenant_id=tenant, role=role))
    return {"Authorization": f"Bearer {token}"}


async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("delete from knowledge_bases where tenant_id = any(:t)"),
                               {"t": list(TENANTS)})
    finally:
        await engine.dispose()


@pytest.fixture
async def client(monkeypatch):
    """整个测试在同一个事件循环里：应用引擎的连接池不能跨循环复用。"""
    await _cleanup()
    init_engine()
    monkeypatch.setattr(kb_routes.kb_service, "current_embed_model_ver", lambda: MODEL_VER)
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(kb_routes.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    clear_tenant()
    await dispose_engine()
    await _cleanup()


async def _create(c: AsyncClient, tenant: str = "kb-t1", name: str = "财务手册",
                  role: str = "admin"):
    return await c.post("/api/v1/kb", json={"name": name, "description": "d"},
                        headers=_auth(tenant, role))


async def test_create_fixes_model_ver_and_detail_round_trip(client):
    r = await _create(client)
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert (data["name"], data["description"], data["embed_model_ver"]) == ("财务手册", "d", MODEL_VER)
    uuid.UUID(data["id"])                                  # id 是合法的 uuid 字符串

    r = await client.get(f"/api/v1/kb/{data['id']}", headers=_auth("kb-t1", "readonly"))
    assert r.status_code == 200 and r.json()["data"]["id"] == data["id"]


async def test_other_tenant_gets_40401(client):
    kb_id = (await _create(client)).json()["data"]["id"]
    r = await client.get(f"/api/v1/kb/{kb_id}", headers=_auth("kb-t2"))
    assert r.status_code == 404 and r.json()["code"] == 40401


async def test_list_only_shows_own_tenant(client):
    mine = (await _create(client, name="自己的库")).json()["data"]["id"]
    await _create(client, tenant="kb-t2", name="别人的库")
    r = await client.get("/api/v1/kb?page=1&page_size=50", headers=_auth("kb-t1", "readonly"))
    assert r.status_code == 200
    data = r.json()["data"]
    assert (data["total"], [i["id"] for i in data["items"]], data["page"]) == (1, [mine], 1)


async def test_duplicate_name_in_tenant_is_40001(client):
    assert (await _create(client, name="同名的库")).status_code == 200
    r = await _create(client, name="同名的库")
    assert r.status_code == 400
    assert r.json()["code"] == 40001 and r.json()["data"] == {"field": "name"}
    # 名称只在租户内唯一，别的租户可以用同一个名字
    assert (await _create(client, tenant="kb-t2", name="同名的库")).status_code == 200


async def test_readonly_role_cannot_create(client):
    r = await _create(client, role="readonly")
    assert r.status_code == 403 and r.json()["code"] == 40301
