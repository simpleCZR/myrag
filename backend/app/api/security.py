"""JWT 签发与校验（HS256）。只做编解码，不落库。

claims：sub = user_id，tenant_id，role，typ（access / refresh），iat，exp。
密钥只来自 settings.jwt_secret，占位值在 get_settings() 处已被拒绝。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import jwt

from app.core.config.settings import get_settings

_ALG = "HS256"
_REQUIRED = ("sub", "tenant_id", "exp")


@dataclass(frozen=True)
class Principal:
    user_id: str
    tenant_id: str
    role: str
    token_type: str = "access"


class TokenError(ValueError):
    """token 无效、过期或被篡改。对调用方一律是未认证，不区分原因。"""


def issue_token(principal: Principal, *, minutes: int | None = None) -> str:
    settings = get_settings()
    now = int(time.time())
    payload = {
        "sub": principal.user_id, "tenant_id": principal.tenant_id, "role": principal.role,
        "typ": principal.token_type, "iat": now,
        "exp": now + 60 * (minutes if minutes is not None else settings.jwt_expire_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=_ALG)


def parse_token(token: str) -> Principal:
    try:
        payload = jwt.decode(token, get_settings().jwt_secret, algorithms=[_ALG],
                             options={"require": list(_REQUIRED)})
    except jwt.PyJWTError as e:            # 过期、签名不对、缺 claim 都是它的子类
        raise TokenError(str(e)) from e
    if not isinstance(payload["tenant_id"], str) or not payload["tenant_id"].strip():
        raise TokenError("tenant_id 缺失")
    return Principal(user_id=str(payload["sub"]), tenant_id=payload["tenant_id"],
                     role=str(payload.get("role") or "member"),
                     token_type=str(payload.get("typ") or "access"))
