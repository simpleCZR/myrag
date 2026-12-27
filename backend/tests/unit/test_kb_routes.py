"""kb 接口里不连库就能测的部分：入参校验、角色、向量模型未配置。"""

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import kb as kb_routes
from app.api.security import Principal, issue_token

ADMIN = issue_token(Principal(user_id="u1", tenant_id="t1", role="admin"))
READONLY = issue_token(Principal(user_id="u2", tenant_id="t1", role="readonly"))


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(kb_routes.router)
    return app


async def call(method: str, path: str, *, headers: dict | None = None, json: dict | None = None):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.request(method, path, headers=headers, json=json)
    return r.status_code, r.json()


async def test_blank_name_is_40001():
    status, body = await call("POST", "/api/v1/kb", headers=_auth(ADMIN), json={"name": "   "})
    assert status == 400
    assert (body["code"], body["message"]) == (40001, "知识库名称不能为空")


async def test_missing_name_is_40001():
    status, body = await call("POST", "/api/v1/kb", headers=_auth(ADMIN), json={"description": "只有描述"})
    assert status == 400 and body["code"] == 40001


async def test_bad_page_is_40001():
    status, body = await call("GET", "/api/v1/kb?page=0", headers=_auth(READONLY))
    assert status == 400 and body["code"] == 40001


async def test_bad_kb_id_is_40001():
    status, body = await call("GET", "/api/v1/kb/not-a-uuid", headers=_auth(READONLY))
    assert status == 400 and body["code"] == 40001


async def test_create_requires_admin():
    status, body = await call("POST", "/api/v1/kb", headers=_auth(READONLY), json={"name": "kb"})
    assert status == 403
    assert (body["code"], body["message"]) == (40301, "无权限执行此操作")


async def test_create_without_embedder_is_50301(monkeypatch):
    def _no_embedder():
        raise kb_routes.kb_service.EmbeddingNotConfigured("text_embedding")

    monkeypatch.setattr(kb_routes.kb_service, "current_embed_model_ver", _no_embedder)
    status, body = await call("POST", "/api/v1/kb", headers=_auth(ADMIN), json={"name": "kb"})
    assert status == 503
    assert (body["code"], body["message"]) == (50301, "向量模型未配置，暂时不能建知识库")
