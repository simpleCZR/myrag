"""删除接口（需要 PG 运行）：文档快照入回收站、清派生数据、处理中拒绝；知识库级联删除；回收站到期清除。"""

import uuid
from datetime import datetime, timedelta, timezone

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
from app.core.db import dispose_engine, init_engine
from app.core.db.tenant_ctx import clear_tenant
from app.core.queue import LocalQueue
from app.core.services import recycle as recycle_service
from app.core.services.recycle import purge_expired
from app.storage.local import LocalObjectStore

T, OTHER = "del-t1", "del-x2"
MODEL_VER = "fake-v9"
USER = uuid.UUID(int=42)
DATA = "删除用的文档。\n\n第二段。".encode("utf-8")
DATA2 = "删除用的另一篇文档。\n\n第二段。".encode("utf-8")   # 同一个库里要两篇时用，内容不同才不会撞查重


class FakeVectorStore:
    def __init__(self) -> None:
        self.deleted: list[list[str]] = []
        self.vers: list[str] = []
        self.fail = False

    async def delete_many(self, ids):
        if self.fail:
            raise RuntimeError("chroma down")
        self.deleted.append(list(ids))
        return len(ids)


def _auth(tenant: str = T, role: str = "admin") -> dict:
    return {"Authorization": f"Bearer {issue_token(Principal(user_id=str(USER), tenant_id=tenant, role=role))}"}


def _url() -> str:
    return get_settings().database.migration_url


async def _run(sql: str, params: dict) -> None:
    engine = create_async_engine(_url())
    try:
        async with engine.begin() as conn:
            await conn.execute(text(sql), params)
    finally:
        await engine.dispose()


async def _one(sql: str, doc_id) -> tuple | None:
    """不受行级安全约束的只读查询，用来核对库里的真实状态。"""
    engine = create_async_engine(_url())
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(sql), {"d": doc_id, "s": str(doc_id)})).first()
    finally:
        await engine.dispose()


async def _count(table: str, where: str, doc_id) -> int:
    return (await _one(f"select count(*) from {table} where {where}", doc_id))[0]


async def _cleanup() -> None:
    t = {"t": [T, OTHER]}
    await _run("delete from recycle where tenant_id = any(:t)", t)
    await _run("delete from knowledge_bases where tenant_id = any(:t)", t)   # 文档跟着级联删


async def _finish(doc_id) -> uuid.UUID:
    """把文档标成 indexed 并放一个分块，等价于 worker 跑完。返回分块 id。"""
    chunk_id = uuid.uuid4()
    await _run("update documents set status = 'indexed' where id = :d", {"d": doc_id})
    await _run("insert into chunks(id, tenant_id, doc_id, chunk_type, seq, content, token_count, metadata)"
               " values (:c, :t, :d, 'text', 0, '第一块', 3, '{}')",
               {"c": chunk_id, "t": T, "d": doc_id})
    return chunk_id


@pytest.fixture
async def env(tmp_path, monkeypatch):
    await _cleanup()
    init_engine()
    monkeypatch.setattr(kb_routes.kb_service, "current_embed_model_ver", lambda: MODEL_VER)
    store, vectors = LocalObjectStore(tmp_path), FakeVectorStore()
    monkeypatch.setattr(doc_routes, "get_object_store", lambda: store)
    monkeypatch.setattr(kb_routes, "get_object_store", lambda: store)
    monkeypatch.setattr(recycle_service, "get_text_vector_store", lambda ver: (vectors.vers.append(ver), vectors)[1])
    monkeypatch.setattr(doc_routes, "get_queue", lambda: LocalQueue())
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(kb_routes.router)
    app.include_router(doc_routes.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c, tmp_path, vectors
    clear_tenant()
    await dispose_engine()
    await _cleanup()


async def _new_kb(c: AsyncClient, tenant: str = T) -> str:
    r = await c.post("/api/v1/kb", headers=_auth(tenant), json={"name": f"kb-{uuid.uuid4().hex[:8]}"})
    assert r.status_code == 200, r.text
    return r.json()["data"]["id"]


async def _upload(c: AsyncClient, kb_id: str, data: bytes = DATA) -> str:
    r = await c.post("/api/v1/documents", headers=_auth(),
                     files={"file": ("a.txt", data)}, data={"kb_id": kb_id})
    assert r.status_code == 200, r.text
    return r.json()["data"]["doc_id"]


# ───────────── 文档删除 ─────────────

async def test_document_delete_snapshots_and_clears(env):
    c, tmp_path, vectors = env
    kb_id = await _new_kb(c)
    doc_id = await _upload(c, kb_id)
    chunk_id = await _finish(doc_id)
    r = await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth())
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert (data["doc_id"], data["kb_id"], data["filename"], data["failures"]) == (doc_id, kb_id, "a.txt", [])
    assert vectors.deleted == [[str(chunk_id)]] and vectors.vers == [MODEL_VER]   # 向量按库固化的模型版本去找
    assert not (tmp_path / f"documents/{T}/{doc_id}.txt").exists()              # 原件
    assert await _count("documents", "id = :d", doc_id) == 0                     # 行
    assert await _count("chunks", "doc_id = :d", doc_id) == 0                   # 分块随外键走
    row = await _one("select source_table, deleted_by, row_snapshot->>'filename', row_snapshot->>'status',"
                     " row_snapshot->>'kb_id' from recycle where source_pk = :s", doc_id)
    assert row == ("documents", USER, "a.txt", "indexed", kb_id)                # 快照


async def test_in_flight_document_is_40901_and_nothing_changes(env):
    c, tmp_path, vectors = env
    kb_id = await _new_kb(c)
    doc_id = await _upload(c, kb_id)                                            # 刚上传：uploading
    r = await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth())
    assert r.status_code == 409
    assert (r.json()["code"], r.json()["data"]) == (40901, {"doc_id": doc_id, "status": "uploading"})
    assert await _count("documents", "id = :d", doc_id) == 1
    assert (tmp_path / f"documents/{T}/{doc_id}.txt").exists()
    assert await _count("recycle", "source_pk = :s", doc_id) == 0
    assert vectors.deleted == []


async def test_other_tenant_and_repeat_are_40401(env):
    c, _, _ = env
    kb_id = await _new_kb(c)
    doc_id = await _upload(c, kb_id)
    r = await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth(tenant=OTHER))
    assert r.status_code == 404 and r.json()["code"] == 40401
    assert await _count("documents", "id = :d", doc_id) == 1                     # 别的租户删不动
    await _finish(doc_id)                                                        # 刚上传是 uploading，先处理完才允许删
    assert (await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth())).status_code == 200
    r = await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth())
    assert r.status_code == 404 and r.json()["code"] == 40401
    assert await _count("recycle", "source_pk = :s", doc_id) == 1               # 重复删除不留第二份快照


async def test_roles_on_document_delete(env):
    c, _, _ = env
    kb_id = await _new_kb(c)
    doc_id = await _upload(c, kb_id)
    r = await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth(role="readonly"))
    assert r.status_code == 403 and r.json()["code"] == 40301
    await _finish(doc_id)
    assert (await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth(role="member"))).status_code == 200


async def test_vector_failure_is_reported_but_delete_completes(env):
    c, tmp_path, vectors = env
    vectors.fail = True
    kb_id = await _new_kb(c)
    doc_id = await _upload(c, kb_id)
    await _finish(doc_id)
    r = await c.delete(f"/api/v1/documents/{doc_id}", headers=_auth())
    assert r.status_code == 200, r.text
    failure = r.json()["data"]["failures"][0]
    assert failure["step"] == "vector_text" and "chroma down" in failure["error"]
    assert await _count("documents", "id = :d", doc_id) == 0                     # 记下来，不挡住删除
    assert not (tmp_path / f"documents/{T}/{doc_id}.txt").exists()


# ───────────── 知识库删除 ─────────────

async def test_kb_delete_cascades_to_every_document(env):
    c, _, vectors = env
    kb_id, keep_id = await _new_kb(c), await _new_kb(c)
    docs = [await _upload(c, kb_id), await _upload(c, kb_id, DATA2)]            # 两篇内容不同，不撞查重
    for d in docs:
        await _finish(d)
    r = await c.delete(f"/api/v1/kb/{kb_id}", headers=_auth())
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert (data["kb_id"], data["failures"]) == (kb_id, []) and sorted(data["deleted_docs"]) == sorted(docs)
    assert await _count("knowledge_bases", "id = :d", kb_id) == 0
    assert await _count("knowledge_bases", "id = :d", keep_id) == 1             # 只删指定的库
    assert len(vectors.deleted) == 2
    assert sorted([await _count("recycle", "source_pk = :s", d) for d in docs]) == [1, 1]
    assert await _count("recycle", "source_pk = :s", kb_id) == 1                # 库自己的一份快照
    assert (await _count("documents", "kb_id = :d", kb_id)) == 0


async def test_empty_kb_can_be_deleted(env):
    c, _, _ = env
    kb_id = await _new_kb(c)
    r = await c.delete(f"/api/v1/kb/{kb_id}", headers=_auth())
    assert r.status_code == 200 and r.json()["data"]["deleted_docs"] == []
    assert await _count("knowledge_bases", "id = :d", kb_id) == 0


async def test_kb_with_in_flight_doc_is_40901_and_nothing_changes(env):
    c, _, vectors = env
    kb_id = await _new_kb(c)
    done = await _upload(c, kb_id)
    await _finish(done)                                                         # 一篇已处理完
    busy = await _upload(c, kb_id, DATA2)                                      # 一篇还在 uploading
    r = await c.delete(f"/api/v1/kb/{kb_id}", headers=_auth())
    assert r.status_code == 409
    assert (r.json()["code"], r.json()["data"]) == (40901, {"doc_ids": [busy]})
    assert await _count("knowledge_bases", "id = :d", kb_id) == 1
    assert await _count("documents", "kb_id = :d", kb_id) == 2
    assert await _count("recycle", "source_pk = :s", kb_id) == 0
    assert vectors.deleted == []


async def test_kb_delete_roles_and_other_tenant(env):
    c, _, _ = env
    kb_id = await _new_kb(c)
    r = await c.delete(f"/api/v1/kb/{kb_id}", headers=_auth(tenant=OTHER))
    assert r.status_code == 404 and r.json()["code"] == 40401
    r = await c.delete(f"/api/v1/kb/{kb_id}", headers=_auth(role="member"))
    assert r.status_code == 403 and r.json()["code"] == 40301
    assert await _count("knowledge_bases", "id = :d", kb_id) == 1


# ───────────── 到期清除 ─────────────

async def test_purge_removes_only_expired_snapshots(env):
    _, _, _ = env                                                              # 只要 init_engine
    old = datetime.now(timezone.utc) - timedelta(days=8)
    for pk, at in (("old-1", old), ("old-2", old), ("new-1", datetime.now(timezone.utc) - timedelta(days=1))):
        await _run("insert into recycle(tenant_id, source_table, source_pk, row_snapshot, deleted_at)"
                   " values (:t, 'documents', :pk, '{}', :at)", {"t": T, "pk": pk, "at": at})
    assert await purge_expired() == 2
    assert (await _one("select count(*) from recycle where tenant_id = :d", T))[0] == 1
