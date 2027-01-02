"""JWT 签发与校验（HS256）。只做编解码，不落库。

claims：sub = user_id，tenant_id，role，typ（access / refresh），iat，exp。
两种 token 用同一个密钥，靠 typ 区分：parse_token 默认只认 access，调用方要显式说清要哪种。
密钥只来自 settings.jwt_secret，占位值在 get_settings() 处已被拒绝。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import jwt

from app.core.config.settings import get_settings

_ALG = "HS256"
_REQUIRED = ("sub", "tenant_id", "exp", "typ")


@dataclass(frozen=True)
class Principal:
    user_id: str
    tenant_id: str
    role: str
    token_type: str = "access"


class TokenError(ValueError):
    """token 无效、过期、被篡改或类型不对。对调用方一律是未认证，不区分原因。"""


def issue_token(principal: Principal, *, minutes: int | None = None) -> str:
    """过期时间按 principal.token_type 取：access 用 jwt_expire_minutes，refresh 用 jwt_refresh_expire_minutes。"""
    settings = get_settings()
    now = int(time.time())
    ttl = minutes if minutes is not None else (
        settings.jwt_expire_minutes if principal.token_type == "access"
        else settings.jwt_refresh_expire_minutes)
    payload = {
        "sub": principal.user_id, "tenant_id": principal.tenant_id, "role": principal.role,
        "typ": principal.token_type, "iat": now, "exp": now + 60 * ttl,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=_ALG)


def parse_token(token: str, *, expected_type: str = "access") -> Principal:
    try:
        payload = jwt.decode(token, get_settings().jwt_secret, algorithms=[_ALG],
                             options={"require": list(_REQUIRED)})
    except jwt.PyJWTError as e:            # 过期、签名不对、缺 claim 都是它的子类
        raise TokenError(str(e)) from e
    if not isinstance(payload["tenant_id"], str) or not payload["tenant_id"].strip():
        raise TokenError("tenant_id 缺失")
    if payload.get("typ") != expected_type:
        raise TokenError(f"token 类型不符，需要 {expected_type}")
    role = payload.get("role")
    if role not in ("admin", "member", "readonly"):   # 与 services.auth.ROLES 一致；不让 security 依赖服务层
        raise TokenError("role 缺失或不合法")
    return Principal(user_id=str(payload["sub"]), tenant_id=payload["tenant_id"],
                     role=role, token_type=expected_type)
