"""认证接口（§3.2）：登录换一对令牌，刷新换新的 access token。两个接口都不要 Bearer。"""
from __future__ import annotations

from dataclasses import replace

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api import deps
from app.api.errors import ApiError, ApiResponse
from app.api.security import Principal, TokenError, issue_token, parse_token
from app.core.config.constants import ErrorCode
from app.core.config.settings import get_settings
from app.core.services import auth as auth_service

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=72)   # bcrypt 的上限；内容不对由比对拒绝


class UserInfo(BaseModel):
    id: str
    username: str
    role: str
    tenant_id: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    expires_in: int            # access token 的有效秒数
    user: UserInfo


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


class Refreshed(BaseModel):
    access_token: str
    expires_in: int


def _principal_of(user: auth_service.AuthUser) -> Principal:
    return Principal(user_id=str(user.id), tenant_id=user.tenant_id, role=user.role)


@router.post("/login", response_model=ApiResponse)
async def login(body: LoginRequest) -> ApiResponse:
    user = await auth_service.authenticate(body.username, body.password)
    if user is None:
        raise ApiError(ErrorCode.UNAUTHENTICATED, "用户名或密码错误")
    principal = _principal_of(user)
    pair = TokenPair(
        access_token=issue_token(principal),                              # typ=access
        refresh_token=issue_token(replace(principal, token_type="refresh")),  # typ=refresh
        expires_in=get_settings().jwt_expire_minutes * 60,
        user=UserInfo(id=principal.user_id, username=user.username,
                      role=principal.role, tenant_id=principal.tenant_id),
    )
    return ApiResponse(data=pair.model_dump())


@router.post("/refresh", response_model=ApiResponse)
async def refresh(body: RefreshRequest) -> ApiResponse:
    """只认 typ=refresh 的 token，拿 access token 来换会被拒。回查用户还在、角色以库为准；不轮换 refresh token。"""
    try:
        principal = await deps.lookup_principal(parse_token(body.refresh_token, expected_type="refresh"))
    except TokenError:
        raise ApiError(ErrorCode.UNAUTHENTICATED, "refresh_token 无效或已过期")
    return ApiResponse(data=Refreshed(
        access_token=issue_token(replace(principal, token_type="access")),
        expires_in=get_settings().jwt_expire_minutes * 60).model_dump())
