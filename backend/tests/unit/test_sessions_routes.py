"""会话接口里不连库就能测的部分：入参校验、角色、未认证。服务层被替身守住——不该被调到就抛。"""

import uuid

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import sessions as sessions_routes
from app.api.security import Principal, issue_token

U_ADMIN = "11111111-1111-1111-1111-111111111111"
U_MEMBER = "22222222-2222-2222-2222-222222222222"
U_READONLY = "33333333-3333-3333-3333-333333333333"
ADMIN = issue_token(Principal(user_id=U_ADMIN, tenant_id="t1", role="admin"))
MEMBER = issue_token(Principal(user_id=U_MEMBER, tenant_id="t1", role="member"))
READONLY = issue_token(Principal(user_id=U_READONLY, tenant_id="t1", role="readonly"))
SID = "44444444-4444-4444-4444-444444444444"


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(sessions_routes.router)
    return app


async def call(method: str, path: str, *, headers: dict | None = None, json: dict | None = None):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.request(method, path, headers=headers, json=json)
    return r.status_code, r.json()


async def _not_called(*args, **kwargs):
    raise AssertionError("服务层不该被调到")


async def test_blank_or_long_title_is_40001():
    for bad in ("   ", "标" * 101):
        status, body = await call("PATCH", f"/api/v1/sessions/{SID}", headers=_auth(MEMBER), json={"title": bad})
        assert status == 400 and body["code"] == 40001
    _, body = await call("PATCH", f"/api/v1/sessions/{SID}", headers=_auth(MEMBER), json={"title": "  "})
    assert (body["message"], body["data"]) == ("会话标题不能为空", {"field": "title"})


async def test_bad_query_params_are_40001():
    for path in ("/api/v1/sessions?page=0", "/api/v1/sessions?page_size=101",
                 f"/api/v1/sessions?q={'x' * 101}", "/api/v1/sessions/not-a-uuid"):
        status, body = await call("GET", path, headers=_auth(READONLY))
        assert status == 400 and body["code"] == 40001, path


async def test_requires_token(monkeypatch):
    monkeypatch.setattr(sessions_routes.sessions_service, "list_sessions", _not_called)
    status, body = await call("GET", "/api/v1/sessions")
    assert (status, body["code"]) == (401, 40101)


async def test_readonly_cannot_rename_or_delete(monkeypatch):
    monkeypatch.setattr(sessions_routes.sessions_service, "rename_session", _not_called)
    monkeypatch.setattr(sessions_routes.sessions_service, "delete_session", _not_called)
    status, body = await call("PATCH", f"/api/v1/sessions/{SID}", headers=_auth(READONLY), json={"title": "新"})
    assert (status, body["code"], body["message"]) == (403, 40301, "无权限执行此操作")
    status, body = await call("DELETE", f"/api/v1/sessions/{SID}", headers=_auth(READONLY))
    assert (status, body["code"]) == (403, 40301)



class _NoScope:
    """空的 session_scope 替身：不连库，也不初始化引擎。"""

    def __init__(self, tenant: str) -> None:
        pass

    async def __aenter__(self):
        return None

    async def __aexit__(self, *exc):
        return False


async def test_list_passes_scope_and_strips_q(monkeypatch):
    seen = {}

    async def _fake(session, **kw):
        seen.clear(); seen.update(kw)
        return [], 0

    monkeypatch.setattr(sessions_routes, "session_scope", _NoScope)
    monkeypatch.setattr(sessions_routes.sessions_service, "list_sessions", _fake)
    status, body = await call("GET", "/api/v1/sessions?q=%20%E5%B9%B4%E5%BA%A6%20&page_size=5", headers=_auth(MEMBER))
    assert (status, body["data"]) == (200, {"items": [], "total": 0, "page": 1, "page_size": 5})
    assert (seen["me"], seen["is_admin"], seen["q"], seen["limit"]) == (uuid.UUID(U_MEMBER), False, "年度", 5)
    await call("GET", "/api/v1/sessions", headers=_auth(ADMIN))
    assert (seen["me"], seen["is_admin"], seen["q"], seen["offset"]) == (uuid.UUID(U_ADMIN), True, None, 0)
