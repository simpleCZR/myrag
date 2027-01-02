"""登录用的用户查找、密码比对、建用户（§3.2）。

- 查找走库函数 app_find_user_by_username：users 表开了行级安全策略，而登录发生在租户确定之前，
  应用账号直接查会一行都看不到；业务请求又不允许用不受策略约束的连接（红线 24）。
  这个函数是业务请求里唯一能读到 users 的入口：只读、按用户名精确取一行。
- 建用户只给命令行用，属于系统任务，所以走 migration_url。不提供 HTTP 入口：第一个用户没有登录入口可以创建。
"""
from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db.engine import get_session_factory
from app.core.services.passwords import (
    DUMMY_HASH, MAX_PASSWORD_BYTES, hash_password, verify_password,
)

ROLES = ("admin", "member", "readonly")
MIN_PASSWORD_BYTES = 8
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.@-]{3,128}$")

_LOOKUP = text(
    "select id, tenant_id, username, password_hash, role "
    "from public.app_find_user_by_username(:username)")
_LOOKUP_BY_ID = text(
    "select id, tenant_id, role "
    "from public.app_find_user_by_id(:t, :i)")


@dataclass(frozen=True)
class AuthUser:
    """登录查到的一行。只在这里和接口之间传递，不要写进响应。"""
    id: uuid.UUID
    tenant_id: str
    username: str
    password_hash: str
    role: str


class UserExistsError(ValueError):
    """用户名已被占用。用户名全局唯一。"""


class InvalidUserInput(ValueError):
    """建用户的入参不合法。"""


async def find_user_by_username(username: str) -> AuthUser | None:
    """用应用连接调库函数。不设租户，也不需要设：函数内部以属主身份查。"""
    async with get_session_factory()() as session:
        row = (await session.execute(_LOOKUP, {"username": username})).mappings().first()
    if row is None:
        return None
    return AuthUser(id=row["id"], tenant_id=row["tenant_id"], username=row["username"],
                    password_hash=row["password_hash"], role=row["role"])

@dataclass(frozen=True)
class UserRole:
    """app_find_user_by_id 的一行：只有 id / tenant_id / role，不带用户名和密码散列。"""
    id: uuid.UUID
    tenant_id: str
    role: str


async def find_user_by_id(*, tenant_id: str, user_id: uuid.UUID) -> UserRole | None:
    """按 (tenant_id, id) 回查用户，给 get_principal / refresh 用：用户还在才放行，角色以库为准。库函数只回 id / tenant_id / role。"""
    async with get_session_factory()() as session:
        row = (await session.execute(_LOOKUP_BY_ID, {"t": tenant_id, "i": user_id})).mappings().first()
    if row is None:
        return None
    return UserRole(id=row["id"], tenant_id=row["tenant_id"], role=row["role"])

async def authenticate(username: str, password: str) -> AuthUser | None:
    """用户名或密码不对都返回 None，由接口报同一句话，不透露是哪一个。"""
    user = await find_user_by_username(username)
    ok = await asyncio.to_thread(verify_password, password,
                                 user.password_hash if user is not None else DUMMY_HASH)
    return user if (user is not None and ok) else None


def _validate(tenant_id: str, username: str, password: str, role: str) -> None:
    if not isinstance(tenant_id, str) or not tenant_id.strip() or len(tenant_id) > 64:
        raise InvalidUserInput("tenant_id 必须是 1~64 个字符")
    if not _USERNAME_RE.match(username):
        raise InvalidUserInput("用户名只能是字母、数字、_ . @ -，长度 3~128")
    if role not in ROLES:
        raise InvalidUserInput(f"role 只能是 {' / '.join(ROLES)}")
    size = len(password.encode("utf-8"))
    if size < MIN_PASSWORD_BYTES:
        raise InvalidUserInput(f"密码至少 {MIN_PASSWORD_BYTES} 个字节")
    if size > MAX_PASSWORD_BYTES:
        raise InvalidUserInput(f"密码不能超过 {MAX_PASSWORD_BYTES} 个字节")


async def create_user(*, tenant_id: str, username: str, password: str, role: str = "member") -> uuid.UUID:
    """系统任务，走 migration_url：users 表上是强制行级安全策略，应用账号不设租户写不进去。"""
    _validate(tenant_id, username, password, role)
    url = get_settings().database.migration_url
    if not url:
        raise RuntimeError("建用户需要 database.migration_url")
    password_hash = await asyncio.to_thread(hash_password, password)
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            try:
                res = await conn.execute(text(
                    "insert into users (id, tenant_id, username, password_hash, role)"
                    " values (gen_random_uuid(), :t, :u, :h, :r) returning id"),
                    {"t": tenant_id, "u": username, "h": password_hash, "r": role})
            except IntegrityError as e:          # 用户名上有唯一约束
                raise UserExistsError(f"用户名已存在: {username}") from e
            return res.scalar()                # execute 的结果直接取值，scalar() 不需要 await
    finally:
        await engine.dispose()
