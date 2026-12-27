"""上传接口里不连库就能测的部分：表单校验、类型、大小、空文件、解析器、模型版本、角色。"""

import uuid
from types import SimpleNamespace

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import documents as doc_routes
from app.api.security import Principal, issue_token

KB = uuid.uuid4()
ADMIN = issue_token(Principal(user_id="u1", tenant_id="t1", role="admin"))
READONLY = issue_token(Principal(user_id="u2", tenant_id="t1", role="readonly"))
_UNSET = object()


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _patch(monkeypatch, *, kb_ver: str = "fake-v1", loader=_UNSET) -> None:
    """知识库归属和模型版本换成假的；解析器只有显式传了才替换。

    不替换时用真实的，也就是 models.yaml 里的假解析器，这些用例只需要它存在。"""
    async def _kb(_kb_id):
        return KB, "kb", kb_ver

    monkeypatch.setattr(doc_routes, "kb_owned", _kb)
    if loader is not _UNSET:
        monkeypatch.setattr(doc_routes.factory, "get_loader", lambda: loader)
    monkeypatch.setattr(doc_routes.kb_service, "current_embed_model_ver", lambda: "fake-v1")



def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(doc_routes.router)
    return app


async def upload(*, token: str, content: bytes = b"hello", name: str = "a.txt",
                 kb_id=KB, force: str = "false"):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        return await client.post("/api/v1/documents", headers=_auth(token),
                                 files={"file": (name, content)},
                                 data={"kb_id": str(kb_id), "force": force})


async def test_bad_kb_id_is_40001():
    r = await upload(token=ADMIN, kb_id="not-a-uuid")
    assert r.status_code == 400 and r.json()["code"] == 40001


async def test_unsupported_type_is_40002(monkeypatch):
    _patch(monkeypatch)
    r = await upload(token=ADMIN, name="setup.exe")
    assert r.status_code == 400
    body = r.json()
    assert body["code"] == 40002 and ".txt" in body["data"]["allowed"]


async def test_too_large_is_40002(monkeypatch):
    _patch(monkeypatch)
    cfg = SimpleNamespace(max_mb=1, allowed_exts=(".txt",))
    monkeypatch.setattr(doc_routes, "get_settings", lambda: SimpleNamespace(upload=cfg))
    r = await upload(token=ADMIN, content=b"x" * (2 * 1024 * 1024))
    assert r.status_code == 400
    assert r.json()["code"] == 40002 and "上限" in r.json()["message"]


async def test_empty_file_is_40002(monkeypatch):
    _patch(monkeypatch)
    r = await upload(token=ADMIN, content=b"")
    assert r.status_code == 400 and r.json()["code"] == 40002


async def test_no_loader_is_50301(monkeypatch):
    _patch(monkeypatch, loader=None)
    r = await upload(token=ADMIN)
    assert r.status_code == 503 and r.json()["code"] == 50301


async def test_kb_model_ver_mismatch_is_40001(monkeypatch):
    _patch(monkeypatch, kb_ver="other-v9")             # 知识库固化的是另一个模型版本
    r = await upload(token=ADMIN)
    assert r.status_code == 400
    body = r.json()
    assert body["code"] == 40001 and body["data"] == {"field": "kb_id"}


async def test_readonly_cannot_upload():
    r = await upload(token=READONLY)
    assert r.status_code == 403 and r.json()["code"] == 40301
