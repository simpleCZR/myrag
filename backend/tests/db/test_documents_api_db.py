"""文档上传（需要 PG 运行）：存原件、建行、入队三步对得上；查重；队列满时整单撤销。"""

import hashlib
import uuid

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import documents as doc_routes
from app.api.routes import kb as kb_routes
from app.api.security import Principal, issue_token
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine, session_scope, set_tenant
from app.core.db.tenant_ctx import clear_tenant
from app.core.queue import IndexJob, LocalQueue
from app.storage.local import LocalObjectStore

T = "doc-t1"
DATA = "GPU 配置说明。\n\n第二段。".encode("utf-8")
MODEL_VER = "fake-v9"


def _auth(tenant: str = T, role: str = "admin") -> dict:
    token = issue_token(Principal(user_id="u", tenant_id=tenant, role=role))
    return {"Authorization": f"Bearer {token}"}


async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:          # 删知识库，文档跟着级联删
            await conn.execute(text("delete from knowledge_bases where tenant_id = :t"), {"t": T})
    finally:
        await engine.dispose()


async def _doc_count() -> int:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(
                "select count(*) from documents where tenant_id = :t"), {"t": T})).scalar()
    finally:
        await engine.dispose()


@pytest.fixture
async def env(tmp_path, monkeypatch):
    """整个测试在同一个事件循环里：应用引擎的连接池不能跨循环复用。"""
    await _cleanup()
    init_engine()
    monkeypatch.setattr(kb_routes.kb_service, "current_embed_model_ver", lambda: MODEL_VER)
    queue = LocalQueue()
    monkeypatch.setattr(doc_routes, "get_object_store", lambda: LocalObjectStore(tmp_path))
    monkeypatch.setattr(doc_routes, "get_queue", lambda: queue)
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(kb_routes.router)
    app.include_router(doc_routes.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c, queue, tmp_path
    clear_tenant()
    await dispose_engine()
    await _cleanup()


async def _new_kb(c: AsyncClient) -> str:
    r = await c.post("/api/v1/kb", headers=_auth(),
                     json={"name": f"kb-{uuid.uuid4().hex[:8]}"})
    assert r.status_code == 200, r.text
    return r.json()["data"]["id"]


async def _upload(c: AsyncClient, kb_id: str, **kw):
    headers = kw.pop("headers", _auth())
    return await c.post("/api/v1/documents", headers=headers,
                        files={"file": (kw.pop("name", "a.txt"), kw.pop("content", DATA))},
                        data={"kb_id": kb_id, "force": kw.pop("force", "false")})


async def test_upload_stores_object_row_and_job(env):
    c, queue, tmp_path = env
    kb_id = await _new_kb(c)
    r = await _upload(c, kb_id)
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert (data["kb_id"], data["filename"], data["status"]) == (kb_id, "a.txt", "uploading")
    assert data["size_bytes"] == len(DATA) and data["content_hash"] == hashlib.sha256(DATA).hexdigest()

    assert (tmp_path / f"documents/{T}/{data['doc_id']}.txt").read_bytes() == DATA    # 原件
    set_tenant(T)
    async with session_scope(T) as s:                                                    # 行
        row = (await s.execute(text(
            "select filename, size_bytes, content_hash, status::text from documents where id = :d"),
            {"d": data["doc_id"]})).first()
        assert tuple(row) == ("a.txt", len(DATA), data["content_hash"], "uploading")
    job = await queue.get()                                                              # 任务
    assert (job.tenant_id, job.doc_id) == (T, data["doc_id"])
    assert data["rebuilt"] is False


async def test_duplicate_is_40901_unless_force(env):
    c, queue, _ = env
    kb_id = await _new_kb(c)
    first = (await _upload(c, kb_id)).json()["data"]["doc_id"]
    r = await _upload(c, kb_id)
    assert r.status_code == 409
    assert (r.json()["code"], r.json()["data"]) == (40901, {"doc_id": first, "kb_id": kb_id})
    assert await _doc_count() == 1

    again = await _upload(c, kb_id, force="true")        # force：重建已有文档，不新建行
    assert again.status_code == 200
    body = again.json()["data"]
    assert (body["doc_id"], body["rebuilt"]) == (first, True)
    assert await _doc_count() == 1
    job = await queue.get()
    assert (job.tenant_id, job.doc_id) == (T, first)


async def test_queue_full_rolls_back_everything(env, monkeypatch):
    c, _, tmp_path = env
    full = LocalQueue(maxsize=1)
    await full.enqueue(IndexJob(tenant_id=T, doc_id=str(uuid.uuid4())))       # 先占满
    monkeypatch.setattr(doc_routes, "get_queue", lambda: full)
    kb_id = await _new_kb(c)
    r = await _upload(c, kb_id)
    assert r.status_code == 429 and r.json()["code"] == 42901
    assert await _doc_count() == 0                                                 # 行没留
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]                   # 原件没留


async def test_other_tenant_kb_is_40401(env):
    c, _, _ = env
    kb_id = await _new_kb(c)                          # doc-t1 的库
    r = await _upload(c, kb_id, headers=_auth(tenant="doc-x2"))
    assert r.status_code == 404 and r.json()["code"] == 40401
