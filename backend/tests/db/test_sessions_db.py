"""会话接口（需要 PG 运行）：可见范围（本人 / admin；无主会话只有 admin 可见）、按最近一轮排序、
改名与删除的归属、删除入回收站、在飞拒删、续聊不能拿别人的会话。users 行是真的：sessions.user_id 是外键。"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import sessions as sessions_routes
from app.api.security import Principal, issue_token
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.tenant_ctx import clear_tenant
from app.core.services import chat as chat_service

TENANTS = ("sess-t1", "sess-t2")
T1, T2 = TENANTS
UA, UB, UADMIN = uuid.UUID(int=1), uuid.UUID(int=2), uuid.UUID(int=3)
S0, S1, S2, S3 = (uuid.UUID(int=i) for i in (10, 11, 12, 13))
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
USERS = ((UA, "sess-u-a", "member"), (UB, "sess-u-b", "member"), (UADMIN, "sess-u-admin", "admin"))


def _auth(user_id: uuid.UUID, tenant: str = T1, role: str = "member") -> dict:
    return {"Authorization": f"Bearer {issue_token(Principal(user_id=str(user_id), tenant_id=tenant, role=role))}"}


def _admin(user_id: uuid.UUID, tenant: str = T1) -> dict:
    return _auth(user_id, tenant, "admin")


async def _run(stmts: list[tuple[str, dict]]) -> None:
    """用不受 RLS 约束的引擎执行：造数和清库。"""
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            for sql, params in stmts:
                await conn.execute(text(sql), params)
    finally:
        await engine.dispose()


async def _scalar(sql: str, params: dict | None = None):
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(sql), params or {})).scalar()
    finally:
        await engine.dispose()


async def _cleanup() -> None:
    t = list(TENANTS)
    await _run([("delete from recycle where tenant_id = any(:t)", {"t": t}),
                ("delete from sessions where tenant_id = any(:t)", {"t": t}),
                ("delete from users where tenant_id = any(:t)", {"t": t})])


def _session(sid: uuid.UUID, tenant: str, user: uuid.UUID | None, title: str, created: datetime):
    return ("insert into sessions (id, tenant_id, user_id, title, created_at) values (:id, :t, :u, :title, :c)",
            {"id": sid, "t": tenant, "u": user, "title": title, "c": created})


def _turn(tid: uuid.UUID, sid: uuid.UUID, seq: int, created: datetime, status: str = "completed",
          tenant: str = T1):
    return ("insert into turns (id, tenant_id, session_id, seq, question, answer, status, created_at, degraded, citations)"
            " values (:id, :t, :s, :seq, 'q', 'a', cast(:st as turn_status), :c, '{}'::jsonb, '[]'::jsonb)",
            {"id": tid, "t": tenant, "s": sid, "seq": seq, "st": status, "c": created})


@pytest.fixture
async def client():
    """整个测试在同一个事件循环里：应用引擎的连接池不能跨循环复用。"""
    await _cleanup()
    await _run([("insert into users (id, tenant_id, username, password_hash, role) values (:id, :t, :n, 'x', :r)",
                 {"id": i, "t": T1, "n": n, "r": r}) for i, n, r in USERS])
    init_engine()
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(sessions_routes.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    clear_tenant()
    await dispose_engine()
    await _cleanup()


async def _seed(*rows):
    await _run(list(rows))


async def test_list_only_own_sorted_by_last_turn(client):
    await _seed(_session(S1, T1, UA, "年报", T0), _session(S2, T1, UA, "预算", T0 + timedelta(hours=2)),
                _session(S3, T1, UB, "别人的", T0 + timedelta(hours=9)),
                _turn(uuid.UUID(int=101), S1, 1, T0 + timedelta(hours=3)))
    r = await client.get("/api/v1/sessions", headers=_auth(UA))
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert (d["total"], [i["id"] for i in d["items"]], [i["turn_count"] for i in d["items"]]) == (2, [str(S1), str(S2)], [1, 0])
    assert d["items"][0]["updated_at"] == "2026-01-01T03:00:00Z" and d["items"][1]["updated_at"] == "2026-01-01T02:00:00Z"
    assert d["items"][0]["title"] == "年报"
    # 分页与标题搜索
    d = (await client.get("/api/v1/sessions?page=2&page_size=1", headers=_auth(UA))).json()["data"]
    assert (d["total"], [i["id"] for i in d["items"]]) == (2, [str(S2)])
    d = (await client.get("/api/v1/sessions?q=%E5%B9%B4", headers=_auth(UA))).json()["data"]
    assert [i["id"] for i in d["items"]] == [str(S1)]


async def test_admin_sees_all_but_not_other_tenant(client):
    await _seed(_session(S0, T1, None, "无主", T0), _session(S1, T1, UB, "B的", T0), _session(S3, T2, UB, "别租户", T0))
    ids = [i["id"] for i in (await client.get("/api/v1/sessions", headers=_auth(UA))).json()["data"]["items"]]
    assert ids == []                                   # 无主会话和别人的会话对普通成员都不可见
    ids = sorted(i["id"] for i in (await client.get("/api/v1/sessions", headers=_admin(UADMIN))).json()["data"]["items"])
    assert ids == sorted([str(S0), str(S1)])
    for sid in (S0, S1):
        r = await client.get(f"/api/v1/sessions/{sid}", headers=_admin(UADMIN))
        assert r.status_code == 200 and r.json()["data"]["id"] == str(sid)
    assert (await client.get(f"/api/v1/sessions/{S0}", headers=_admin(UADMIN))).json()["data"]["user_id"] is None
    assert (await client.get(f"/api/v1/sessions/{S3}", headers=_admin(UADMIN))).status_code == 404   # 别的租户
    assert (await client.get(f"/api/v1/sessions/{S1}", headers=_auth(UB, T2))).status_code == 404


async def test_detail_turns_in_order_and_404(client):
    await _seed(_session(S1, T1, UA, "年报", T0),
                _turn(uuid.UUID(int=102), S1, 2, T0 + timedelta(hours=2)),
                _turn(uuid.UUID(int=101), S1, 1, T0 + timedelta(hours=1)))
    r = await client.get(f"/api/v1/sessions/{S1}", headers=_auth(UA, role="readonly"))
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert (d["user_id"], [t["seq"] for t in d["turns"]], d["turn_count"]) == (str(UA), [1, 2], 2)
    assert (d["turns"][0]["status"], d["turns"][0]["route"]) == ("completed", None)
    assert d["updated_at"] == "2026-01-01T02:00:00Z"
    r = await client.get(f"/api/v1/sessions/{uuid.UUID(int=999)}", headers=_auth(UA))
    assert (r.status_code, r.json()["code"]) == (404, 40401)
    assert (await client.get(f"/api/v1/sessions/{S1}", headers=_auth(UB))).status_code == 404     # 别人的


async def test_rename_owner_or_admin(client):
    await _seed(_session(S1, T1, UA, "旧名", T0), _session(S0, T1, None, "无主", T0))
    r = await client.patch(f"/api/v1/sessions/{S1}", headers=_auth(UB), json={"title": "不是我的"})
    assert (r.status_code, r.json()["code"]) == (404, 40401)
    r = await client.patch(f"/api/v1/sessions/{S1}", headers=_admin(UADMIN), json={"title": " 管理员改的 "})
    assert r.status_code == 200 and r.json()["data"] == {"id": str(S1), "title": "管理员改的"}
    r = await client.patch(f"/api/v1/sessions/{S0}", headers=_auth(UA), json={"title": "x"})
    assert r.status_code == 404                                               # 看不到无主会话
    assert (await client.patch(f"/api/v1/sessions/{S0}", headers=_admin(UADMIN), json={"title": "x"})).status_code == 200


async def test_delete_snapshots_and_removes(client):
    t1, t2 = uuid.UUID(int=101), uuid.UUID(int=102)
    await _seed(_session(S1, T1, UA, "年报", T0), _turn(t1, S1, 1, T0), _turn(t2, S1, 2, T0 + timedelta(hours=1)),
                _session(S2, T1, UA, "没有轮次", T0))
    r = await client.delete(f"/api/v1/sessions/{S1}", headers=_auth(UA))
    assert r.status_code == 200 and r.json()["data"] == {"session_id": str(S1), "deleted_turns": 2}
    assert await _scalar("select count(*) from sessions where id = :id", {"id": S1}) == 0
    assert await _scalar("select count(*) from turns where session_id = :id", {"id": S1}) == 0
    row = await _scalar("select row_snapshot::text from recycle where source_table = 'sessions' and source_pk = :pk",
                        {"pk": str(S1)})
    assert row and '"session"' in row and '"turns"' in row and '"seq": 2' in row
    assert await _scalar("select deleted_by from recycle where source_pk = :pk", {"pk": str(S1)}) == UA
    # 没有轮次的会话也能删
    r = await client.delete(f"/api/v1/sessions/{S2}", headers=_auth(UA))
    assert r.status_code == 200 and r.json()["data"]["deleted_turns"] == 0
    # 别人的会话：404，不泄露；行还在
    await _seed(_session(S3, T1, UB, "B的", T0))
    assert (await client.delete(f"/api/v1/sessions/{S3}", headers=_auth(UA))).status_code == 404
    assert await _scalar("select count(*) from sessions where id = :id", {"id": S3}) == 1


async def test_delete_in_flight_is_40901_nothing_moved(client):
    t_run, t_wait = uuid.UUID(int=101), uuid.UUID(int=102)
    await _seed(_session(S1, T1, UA, "在跑", T0), _turn(t_run, S1, 1, T0, status="running"),
                _session(S2, T1, UA, "待批", T0), _turn(t_wait, S2, 1, T0, status="waiting_user"),
                _turn(uuid.UUID(int=103), S2, 2, T0))
    for sid, tid in ((S1, t_run), (S2, t_wait)):
        r = await client.delete(f"/api/v1/sessions/{sid}", headers=_auth(UA))
        assert (r.status_code, r.json()["code"]) == (409, 40901), r.text
        assert r.json()["data"] == {"turn_ids": [str(tid)]}
    assert await _scalar("select count(*) from sessions where tenant_id = :t", {"t": T1}) == 2
    assert await _scalar("select count(*) from turns where tenant_id = :t", {"t": T1}) == 3
    assert await _scalar("select count(*) from recycle where tenant_id = :t", {"t": T1}) == 0


async def test_start_turn_rejects_other_users_session(client):
    await _seed(_session(S1, T1, UA, "年报", T0), _turn(uuid.UUID(int=101), S1, 1, T0),
                _session(S0, T1, None, "无主", T0))
    for sid, who, admin in ((S1, UB, False), (S0, UB, False), (S0, UA, False)):
        with pytest.raises(chat_service.ChatError) as e:
            await chat_service.start_turn(T1, user_id=who, session_id=sid, query="hi", is_admin=admin)
        assert e.value.code == 40401
        assert await _scalar("select count(*) from turns where tenant_id = :t", {"t": T1}) == 1
    await chat_service.start_turn(T1, user_id=UA, session_id=S1, query="再问一句")
    d = (await client.get(f"/api/v1/sessions/{S1}", headers=_auth(UA))).json()["data"]
    assert [t["seq"] for t in d["turns"]] == [1, 2] and d["turns"][1]["status"] == "running"
    assert (await client.delete(f"/api/v1/sessions/{S1}", headers=_auth(UA))).status_code == 409   # 刚开的一轮在飞
