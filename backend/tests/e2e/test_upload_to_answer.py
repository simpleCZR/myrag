"""端到端（需要 PG 运行，模型全 fake）：建库 → 上传 → worker 入库到 indexed → 问答拿到引用。

只断言链路：有引用、无降级、引用都指向本文档的块。假底座的向量没有语义，不比较召回顺序。
"""
import asyncio
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.security import Principal, issue_token
from app.core.config.settings import get_settings
from app.core.models import factory
from app.core.queue import reset_queue
from app.lifespan import lifespan
from app.main import create_app
from app.storage import get_object_store

T = "e2e-t1"
U = str(uuid.uuid4())                   # 问答要用真实用户：sessions.user_id 是指向 users 的外键
DOC = ("年假申请流程\n\n员工申请年假时，需要先在 OA 系统的休假管理模块填写休假申请单，"
       "由直属主管审批。\n\n病假\n\n病假需要提供医疗证明。\n").encode("utf-8")
QUERY = "如何申请年假"


async def _sql(stmt: str, params: dict, *, fetch: bool = False):
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            res = await conn.execute(text(stmt), params)
            return [r[0] for r in res.all()] if fetch else None
    finally:
        await engine.dispose()


async def _cleanup() -> None:
    await _sql("delete from turns where tenant_id = :t", {"t": T})            # 先子后父
    await _sql("delete from sessions where tenant_id = :t", {"t": T})
    await _sql("delete from knowledge_bases where tenant_id = :t", {"t": T})  # 文档跟着级联删
    await _sql("delete from users where tenant_id = :t", {"t": T})


async def _seed_user() -> None:
    """建会话时 user_id 要能通过外键，所以先种一个用户。password_hash 是非空列，
    测试直接签发 token 不走登录，给空串即可。username 全局唯一，用随机后缀。"""
    await _sql("insert into users (id, tenant_id, username, password_hash, role)"
               " values (:id, :t, :n, '', 'admin')",
               {"id": uuid.UUID(U), "t": T, "n": f"e2e-{U[:8]}"})


def _headers(tenant: str = T) -> dict:
    token = issue_token(Principal(user_id=U, tenant_id=tenant, role="admin"))
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def c(tmp_path, monkeypatch):
    """存储、向量库、队列全指到临时目录；worker 由 lifespan 拉起，上传后才会真正入库。"""
    monkeypatch.setenv("CONFIG_ENV_storage__local_root", str(tmp_path / "objects"))
    monkeypatch.setenv("CONFIG_ENV_chroma__persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setenv("CONFIG_ENV_queue__backend", "local")
    get_settings.cache_clear()
    get_object_store.cache_clear()
    factory.reset_for_test()
    reset_queue()
    try:
        await _cleanup()
        await _seed_user()
        async with lifespan(None):
            async with AsyncClient(transport=ASGITransport(app=create_app()),
                                   base_url="http://test") as client:
                yield client
    finally:
        # 还原放在单独的 try 里：清理失败也要把全局状态恢复，否则污染后面的测试
        try:
            await _cleanup()
        finally:
            get_settings.cache_clear()
            get_object_store.cache_clear()
            factory.reset_for_test()
            reset_queue()


async def _new_kb(c) -> str:
    r = await c.post("/api/v1/kb", headers=_headers(), json={"name": "员工手册"})
    assert r.status_code == 200, r.text
    return r.json()["data"]["id"]


async def _wait_indexed(c, doc_id: str) -> None:
    row = {}
    for _ in range(100):                               # 最多等 20 秒
        row = (await c.get(f"/api/v1/documents/{doc_id}", headers=_headers())).json()["data"]
        if row["status"] == "indexed":
            return
        await asyncio.sleep(0.2)
    pytest.fail(f"20 秒内没到 indexed：{row.get('status')} {row.get('error_msg')}")


async def test_upload_then_answer_cites_this_document(c):
    kb_id = await _new_kb(c)
    r = await c.post("/api/v1/documents", headers=_headers(),
                     files={"file": ("年假.txt", DOC)}, data={"kb_id": kb_id})
    assert r.status_code == 200, r.text
    doc_id = r.json()["data"]["doc_id"]
    await _wait_indexed(c, doc_id)

    r = await c.post("/api/v1/chat", headers=_headers(),
                     json={"query": QUERY, "kb_id": kb_id, "stream": False})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert QUERY in data["answer"]                     # fake LLM 原样回显问题
    assert data["degraded"] == []
    assert data["citations"], "已经 indexed，但问答没拿到任何引用"
    assert all(x["type"] == "text" and x["doc_id"] == doc_id for x in data["citations"])
    assert {x["chunk_id"] for x in data["citations"]} <= set(
        await _sql("select id::text from chunks where doc_id = :d", {"d": doc_id}, fetch=True))

    saved = await _sql("select jsonb_array_length(citations) from turns where id = :t",
                       {"t": data["turn_id"]}, fetch=True)
    assert saved == [len(data["citations"])]           # 引用落库和返回的一致


async def test_chat_without_kb_has_no_citations(c):
    r = await c.post("/api/v1/chat", headers=_headers(), json={"query": "你好", "stream": False})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["citations"] == [] and data["degraded"] == [] and data["answer"]


async def test_other_tenant_kb_is_40401(c):
    kb_id = await _new_kb(c)
    r = await c.post("/api/v1/chat", headers=_headers(tenant="e2e-x2"),
                     json={"query": QUERY, "kb_id": kb_id, "stream": False})
    assert r.status_code == 404 and r.json()["code"] == 40401
