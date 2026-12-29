"""聊天落库（需要 PG 运行）：跨租户 40401（RLS）与 PG 枚举对齐。RAG 直答的落库/断开测试随路径退役（决策 A，3d-5）；Agent 落库见 test_agent_persist_db。"""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import chat as chat_routes
from app.core.services.chat import start_turn
from app.api.security import Principal, issue_token
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.models import StopReason, TurnStatus
from app.core.db.tenant_ctx import clear_tenant

TENANT, OTHER = "chat-t1", "chat-t2"


def _auth(tenant: str) -> dict:
    return {"Authorization": f"Bearer {issue_token(Principal(user_id='u', tenant_id=tenant, role='readonly'))}"}



async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            for table in ("traces", "turns", "sessions"):
                await conn.execute(text(f"delete from {table} where tenant_id = :t"), {"t": TENANT})
    finally:
        await engine.dispose()


@pytest.fixture
async def client(monkeypatch):
    await _cleanup()
    init_engine()
    monkeypatch.setattr(chat_routes.factory, "get_chat_model", lambda *a, **kw: object())   # 决策模型就位，才能走到开轮
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(chat_routes.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    clear_tenant()
    await dispose_engine()
    await _cleanup()


async def _ask(c: AsyncClient, query: str, session_id: str | None = None, tenant: str = TENANT):
    body = {"query": query, "stream": False, "session_id": session_id}
    return await c.post("/api/v1/chat", json=body, headers=_auth(tenant))


async def _rows(sql: str, **params):
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(sql), params)).all()
    finally:
        await engine.dispose()


async def test_other_tenant_session_is_40401(client):
    session_id = str((await start_turn(TENANT, user_id=None, session_id=None, query="第一问")).session_id)   # 直接建会话：这里测的是 RLS，不跑 Agent 图
    r = await _ask(client, "接着说", session_id, tenant=OTHER)
    assert r.status_code == 404 and r.json()["code"] == 40401



@pytest.mark.parametrize(("typname", "values"), [
    ("turn_status", [e.value for e in TurnStatus]),
    ("turn_stop_reason", [e.value for e in StopReason]),
])
async def test_pg_enum_labels_match_models(typname, values):
    """PG enum labels must equal the model enum, in order. Catches a migration that
    creates the type with literal labels that drift from the model (or vice versa)."""
    rows = await _rows("select e.enumlabel from pg_enum e join pg_type ty on ty.oid = e.enumtypid where ty.typname = :n order by e.enumsortorder", n=typname)
    assert [r[0] for r in rows] == values
