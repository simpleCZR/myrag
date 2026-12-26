"""登录查找函数（需要 PG 运行，迁移 c3d7e9f1a2b4 已执行）。

应用账号不设租户也能查到；PUBLIC 没有执行权限，只有应用账号有。
"""

import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db.tenant_ctx import clear_tenant
from app.core.services.passwords import hash_password

TENANT = "auth-fn"
FN = "public.app_find_user_by_username"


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
    """用应用连接执行，并且不设租户：和登录时的条件一样。"""
    engine = create_async_engine(get_settings().database.url)
    try:
        async with engine.connect() as conn:
            res = await conn.execute(text(stmt), params or {})
            return res.scalar() if scalar else res.mappings().first()
    finally:
        await engine.dispose()


@pytest.fixture
def seeded() -> dict:
    username = f"fn-{uuid.uuid4().hex[:8]}"
    password_hash = hash_password("some-password-123")
    _run(_as_admin("delete from users where tenant_id = :t", {"t": TENANT}))
    _run(_as_admin(
        "insert into users (id, tenant_id, username, password_hash, role)"
        " values (gen_random_uuid(), :t, :u, :h, 'member')",
        {"t": TENANT, "u": username, "h": password_hash}))
    clear_tenant()
    yield {"username": username, "hash": password_hash}
    clear_tenant()
    _run(_as_admin("delete from users where tenant_id = :t", {"t": TENANT}))


def test_app_role_finds_user_without_tenant_context(seeded):
    found = _run(_as_app(f"select tenant_id, role, password_hash from {FN}(:u)",
                         {"u": seeded["username"]}))
    assert found is not None
    assert (found["tenant_id"], found["role"], found["password_hash"]) == (TENANT, "member", seeded["hash"])
    assert _run(_as_app(f"select {FN}(:u)", {"u": "no-such-user"})) is None


def test_only_app_role_may_execute():
    # 不带角色名 = 当前连接的角色，也就是应用账号
    assert _run(_as_app(f"select has_function_privilege('{FN}(text)', 'EXECUTE')", scalar=True)) is True
    assert _run(_as_app(
        f"select has_function_privilege('public', '{FN}(text)', 'EXECUTE')", scalar=True)) is False
