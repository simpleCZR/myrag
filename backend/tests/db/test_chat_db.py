"""聊天落库（需要 PG 运行）：不带库的直路走假模型，验证建会话、轮次号、答案与 span 写入、历史带上、跨租户 40401。"""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import chat as chat_routes
from app.core.services.chat import run_turn, start_turn
from app.api.security import Principal, issue_token
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.models import StopReason, TurnStatus
from app.core.db.tenant_ctx import clear_tenant

TENANT, OTHER = "chat-t1", "chat-t2"


def _auth(tenant: str) -> dict:
    return {"Authorization": f"Bearer {issue_token(Principal(user_id='u', tenant_id=tenant, role='readonly'))}"}


class EchoLLM:
    """回答里带上看到的Assistant历史条数，用来验证历史确实进了提示词。"""

    def __init__(self) -> None:
        self.seen = []

    async def chat_stream(self, messages, **kw):
        history = [m for m in messages if m["role"] == "assistant"]
        self.seen.append([m["content"] for m in history])
        reply = f"收到历史{len(history)}轮"
        yield reply[:3]
        yield reply[3:]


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
    monkeypatch.setattr(chat_routes.factory, "get_llm", lambda: EchoLLM())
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


async def test_turns_persist_in_order_with_history(client):
    first = (await _ask(client, "第一问")).json()["data"]
    assert first["answer"] == "收到历史0轮"
    second = (await _ask(client, "第二问", first["session_id"])).json()["data"]
    assert (second["answer"], second["session_id"]) == ("收到历史1轮", first["session_id"])

    turns = await _rows("select seq, question, answer, route from turns where session_id = :s order by seq",
                        s=first["session_id"])
    assert [(t.seq, t.question, t.answer, t.route) for t in turns] == [
        (1, "第一问", "收到历史0轮", "chitchat"), (2, "第二问", "收到历史1轮", "chitchat")]
    assert (await _rows("select title from sessions where id = :s", s=first["session_id"]))[0].title == "第一问"
    spans = await _rows("select turn_id, span_name from traces where turn_id = any(:t)",
                        t=[first["turn_id"], second["turn_id"]])
    assert sorted(s.span_name for s in spans) == ["generate", "generate"]   # 不检索，只有生成这一段


async def test_other_tenant_session_is_40401(client):
    session_id = (await _ask(client, "第一问")).json()["data"]["session_id"]
    r = await _ask(client, "接着说", session_id, tenant=OTHER)
    assert r.status_code == 404 and r.json()["code"] == 40401



async def test_completed_turn_has_status_and_finished_at(client):
    data = (await _ask(client, "status-check")).json()["data"]
    row = (await _rows(
        "select status, stop_reason, finished_at from turns where id = :t",
        t=data["turn_id"],
    ))[0]
    assert (row.status, row.stop_reason) == ("completed", "final")
    assert row.finished_at is not None

async def test_client_disconnect_persists_cancelled():
    """客户端中途断开：在 turn_end 之前关掉事件流，轮次记 cancelled / "cancelled" 并落 finished_at。"""
    await _cleanup()
    init_engine()
    try:
        plan = await start_turn(TENANT, user_id=None, session_id=None, query="断开测试")
        gen = run_turn(plan, tenant_id=TENANT, query="断开测试", kb_id=None, retriever=None, llm=EchoLLM())
        seen = False
        async for ev in gen:  # 拉到第一个 token 就停：生成还没结束，turn_end 没发
            if ev["event"] == "token":
                seen = True
                break
        assert seen, "没等到 token 事件"
        await gen.aclose()  # 在 yield 处抛 GeneratorExit，等价于客户端断开
        row = (await _rows("select status, stop_reason, finished_at from turns where tenant_id = :t", t=TENANT))[0]
        assert (row.status, row.stop_reason) == ("cancelled", "cancelled")
        assert row.finished_at is not None
    finally:
        clear_tenant()
        await dispose_engine()
        await _cleanup()


@pytest.mark.parametrize(("typname", "values"), [
    ("turn_status", [e.value for e in TurnStatus]),
    ("turn_stop_reason", [e.value for e in StopReason]),
])
async def test_pg_enum_labels_match_models(typname, values):
    """PG enum labels must equal the model enum, in order. Catches a migration that
    creates the type with literal labels that drift from the model (or vice versa)."""
    rows = await _rows("select e.enumlabel from pg_enum e join pg_type ty on ty.oid = e.enumtypid where ty.typname = :n order by e.enumsortorder", n=typname)
    assert [r[0] for r in rows] == values
