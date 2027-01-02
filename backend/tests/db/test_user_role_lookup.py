"""用户角色回查函数（需要 PG 运行，迁移 d4f7a9c2e6b1 已执行）。

按 (tenant_id, id) 精确取一行，不返回 password_hash；应用账号不设租户也能查；PUBLIC 没有执行权限。
测试用户只建在 hitl-own-rl 租户、用户名带 hitl-own- 前缀，建删都走迁移角色；不碰真实用户。
"""

import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db.tenant_ctx import clear_tenant
from app.core.services.passwords import hash_password

TENANT = "hitl-own-rl"
FN = "public.app_find_user_by_id"

def _run(coro):
    return asyncio.run(coro)

async def _as_admin(stmt: str, params: dict) -> None:
    """建和删测试数据用超级用户连接；应用账号写不进 users。"""
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text(stmt), params)
    finally:
        await engine.dispose()

async def _as_app(stmt: str, params: dict | None = None, *, scalar: bool = False):
    """用应用连接执行，并且不设租户：和 get_principal 回查时的条件一样。"""
    engine = create_async_engine(get_settings().database.url)
    try:
        async with engine.connect() as conn:
            res = await conn.execute(text(stmt), params or {})
            return res.scalar() if scalar else res.mappings().first()
    finally:
        await engine.dispose()

_DEL = "delete from users where tenant_id = :t and username like 'hitl-own-%'"
_INS = ("insert into users (id, tenant_id, username, password_hash, role)"
        " values (:i, :t, :u, :h, 'admin')")

@pytest.fixture
def seeded() -> dict:
    user_id = uuid.uuid4()
    username = f"hitl-own-{uuid.uuid4().hex[:12]}"
    password_hash = hash_password("some-password-123")
    _run(_as_admin(_DEL, {"t": TENANT}))
    _run(_as_admin(_INS, {"i": user_id, "t": TENANT, "u": username, "h": password_hash}))
    clear_tenant()
    yield {"id": user_id, "hash": password_hash}
    clear_tenant()
    _run(_as_admin(_DEL, {"t": TENANT}))

def test_lookup_by_tenant_and_id_without_tenant_context(seeded):
    found = _run(_as_app(f"select tenant_id, role from {FN}(:t, :i)", {"t": TENANT, "i": seeded["id"]}))
    assert found is not None
    assert (found["tenant_id"], found["role"]) == (TENANT, "admin")

def test_lookup_needs_matching_tenant_and_id(seeded):
    assert _run(_as_app(f"select {FN}(:t, :i)", {"t": "hitl-own-other", "i": seeded["id"]})) is None
    assert _run(_as_app(f"select {FN}(:t, :i)", {"t": TENANT, "i": uuid.uuid4()})) is None

_OUT_ARGS = ("select string_agg(a, ',' order by o) from pg_proc p cross join lateral unnest(p.proargnames) with ordinality as u(a, o)"
             " where p.proname = 'app_find_user_by_id' and p.pronamespace = 'public'::regnamespace and o > p.pronargs")
_IN_ARGS = ("select string_agg(a, ',' order by o) from pg_proc p cross join lateral unnest(p.proargnames) with ordinality as u(a, o)"
            " where p.proname = 'app_find_user_by_id' and p.pronamespace = 'public'::regnamespace and o > 0 and o <= p.pronargs")

def test_function_returns_no_password_hash():
    """RETURNS TABLE 的列名记在 pg_proc.proargnames 的 pronargs 之后：只能有 id / tenant_id / role。"""
    assert _run(_as_app(_OUT_ARGS, scalar=True)) == "id,tenant_id,role"
    assert _run(_as_app(_IN_ARGS, scalar=True)) == "p_tenant_id,p_id"

def test_only_app_role_may_execute():
    sig = f"{FN}(varchar, uuid)"
    assert _run(_as_app(f"select has_function_privilege('{sig}', 'EXECUTE')", scalar=True)) is True
    assert _run(_as_app(f"select has_function_privilege('public', '{sig}', 'EXECUTE')", scalar=True)) is False
