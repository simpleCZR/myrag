"""请求入口（§3.2）：认证 → set_tenant → 校验 kb_id 归属。

路由里的依赖顺序不能反：先 get_principal，再用 principal 或调 kb_owned。
"""
from __future__ import annotations

import uuid
from dataclasses import replace

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select

from app.core.config.constants import ErrorCode
from app.core.db import session_scope
from app.core.services import auth as auth_service
from app.core.db.models import KnowledgeBase
from app.core.db.tenant_ctx import current_tenant, set_tenant
from app.api.errors import ApiError
from app.api.security import Principal, TokenError, parse_token

_bearer = HTTPBearer(auto_error=False)    # 缺头时由下面报 40101，不用 FastAPI 默认的 403


async def get_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Principal:
    """解析 Bearer token，并把租户设进上下文：之后的写入盖章和 RLS 过滤都以它为准。"""
    if credentials is None or not credentials.credentials:
        raise ApiError(ErrorCode.UNAUTHENTICATED, "缺少 Bearer token")
    try:
        principal = parse_token(credentials.credentials)
    except TokenError:
        raise ApiError(ErrorCode.UNAUTHENTICATED, "token 无效或已过期")
    principal = await lookup_principal(principal)
    set_tenant(principal.tenant_id)
    return principal


async def lookup_principal(principal: Principal) -> Principal:
    """回查 users：用户还在才放行，角色以库为准（令牌里的 role 只是签发那一刻的快照）。

    走 app_find_user_by_id 这个库函数：users 上有强制行级安全策略，应用连接不设租户直接查会一行都看不到；
    业务请求又不能用不受策略约束的连接（红线 24）。查到的行只在认证层用，不进响应。
    """
    try:
        user_id = uuid.UUID(principal.user_id)
    except ValueError:
        raise ApiError(ErrorCode.UNAUTHENTICATED, "用户不存在或已被删除") from None
    user = await auth_service.find_user_by_id(tenant_id=principal.tenant_id, user_id=user_id)
    if user is None:
        raise ApiError(ErrorCode.UNAUTHENTICATED, "用户不存在或已被删除")
    return replace(principal, role=user.role)

def require_roles(*roles: str):
    """角色依赖：require_roles("admin")。角色是 users.role 里的值。"""

    async def _check(principal: Principal = Depends(get_principal)) -> Principal:
        if principal.role not in roles:
            raise ApiError(ErrorCode.FORBIDDEN, "无权限执行此操作")
        return principal

    return _check


async def kb_owned(kb_id: uuid.UUID):
    """kb_id 归属校验：在 RLS 会话里查。

    别的租户的知识库在这里查不到，和“不存在”无法区分，一律按 40401 返回，不泄露它是否存在。
    返回 (id, name, embed_model_ver)，拿不到就抛 40401。
    """
    try:
        tenant_id = current_tenant()
    except RuntimeError as e:
        raise ApiError(ErrorCode.UNAUTHENTICATED, "缺少租户上下文") from e
    async with session_scope(tenant_id) as session:
        row = (await session.execute(
            select(KnowledgeBase.id, KnowledgeBase.name, KnowledgeBase.embed_model_ver)
            .where(KnowledgeBase.id == kb_id))).first()
    if row is None:
        raise ApiError(ErrorCode.NOT_FOUND, f"知识库不存在: {kb_id}")
    return row

def user_uuid(principal: Principal) -> uuid.UUID | None:
    """token 里的用户 id 转 uuid 给审计字段用；转不了记 None，不因为它挡住操作。"""
    try:
        return uuid.UUID(principal.user_id)
    except ValueError:
        return None
