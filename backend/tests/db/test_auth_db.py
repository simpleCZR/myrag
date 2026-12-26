"""建用户和登录比对（需要 PG 运行，迁移 c3d7e9f1a2b4 已执行）。

命令行建的用户能被登录查到，密码比对走真实的 bcrypt。
"""

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.tenant_ctx import clear_tenant
from app.core.services import auth as auth_service

TENANT = "auth-db"
PASSWORD = "correct horse battery"


async def _delete_all() -> None:
    """清测试数据用超级用户连接：users 表上是强制行级安全策略，应用账号不设租户删不掉。"""
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("delete from users where tenant_id = :t"), {"t": TENANT})
    finally:
        await engine.dispose()


def _fresh(prefix: str) -> str:
    """用户名全局唯一，带上随机后缀，跑多少次都不冲突。"""
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


@pytest.fixture
async def db():
    """
    整个测试在同一个事件循环里。应用引擎的连接池是进程级的，连接绑定在创建它的循环上，
    换一个循环去复用会报 Event loop is closed，所以这里不手调 asyncio.run，交给 pytest-asyncio。
    """
    await _delete_all()
    init_engine()                 # find_user_by_username 走应用的会话工厂，引擎要先初始化
    yield
    clear_tenant()
    await dispose_engine()
    await _delete_all()


async def test_create_user_then_found_by_login_lookup(db):
    username = _fresh("alice")
    user_id = await auth_service.create_user(
        tenant_id=TENANT, username=username, password=PASSWORD, role="admin")
    found = await auth_service.find_user_by_username(username)
    assert found is not None and str(found.id) == str(user_id)
    assert (found.tenant_id, found.role) == (TENANT, "admin")
    assert found.password_hash != PASSWORD


async def test_duplicate_username_is_rejected(db):
    username = _fresh("bob")
    await auth_service.create_user(tenant_id=TENANT, username=username, password=PASSWORD)
    with pytest.raises(auth_service.UserExistsError):
        await auth_service.create_user(tenant_id=TENANT, username=username, password=PASSWORD)


async def test_authenticate_accepts_right_password_and_rejects_wrong(db):
    username = _fresh("carol")
    await auth_service.create_user(tenant_id=TENANT, username=username, password=PASSWORD, role="readonly")
    ok = await auth_service.authenticate(username, PASSWORD)
    assert ok is not None and ok.role == "readonly"
    assert await auth_service.authenticate(username, PASSWORD + "x") is None
    assert await auth_service.authenticate(_fresh("nobody"), PASSWORD) is None


async def test_invalid_input_is_rejected_before_touching_db():
    """每条都带完整参数，不合并字典：合并后再覆盖同一个参数会报 TypeError。"""
    bad = [
        dict(tenant_id=TENANT, username="ab", password=PASSWORD, role="member"),           # 用户名太短
        dict(tenant_id=TENANT, username="bad name!", password=PASSWORD, role="member"),    # 非法字符
        dict(tenant_id=TENANT, username=_fresh("dave"), password=PASSWORD, role="boss"),   # 没有这个角色
        dict(tenant_id=TENANT, username=_fresh("erin"), password="short", role="member"),  # 密码太短
    ]
    for case in bad:
        with pytest.raises(auth_service.InvalidUserInput):
            await auth_service.create_user(**case)

