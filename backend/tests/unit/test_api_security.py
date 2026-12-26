"""JWT 签发与校验：往返、过期、篡改、缺 claim。密钥由 conftest 提供。"""

import jwt
import pytest

from app.core.config.settings import get_settings
from app.api.security import Principal, TokenError, issue_token, parse_token

PRINCIPAL = Principal(user_id="u1", tenant_id="t1", role="admin")


def test_token_round_trip():
    token = issue_token(PRINCIPAL)
    out = parse_token(token)
    assert (out.user_id, out.tenant_id, out.role, out.token_type) == ("u1", "t1", "admin", "access")


def test_expired_token_rejected():
    with pytest.raises(TokenError, match="expir"):
        parse_token(issue_token(PRINCIPAL, minutes=-1))


def test_tampered_token_rejected():
    token = issue_token(PRINCIPAL)
    with pytest.raises(TokenError):
        parse_token(token[:-2] + ("AA" if token[-2:] != "AA" else "BB"))


def test_missing_claim_rejected():
    secret = get_settings().jwt_secret
    with pytest.raises(TokenError):
        parse_token(jwt.encode({"sub": "u1"}, secret, algorithm="HS256"))
