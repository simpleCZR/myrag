"""PG chunks 写后端（需要 PG 运行）：幂等写入、派生列、删除、跨租户不可见。"""

import uuid

import pytest
from sqlalchemy import text

from app.core.db import dispose_engine, init_engine, session_scope
from app.core.rag.consistency import ChunkWrite
from app.core.rag.pg_sync_backend import PgChunkSyncBackend
from app.core.utils.ids import deterministic_uuid
from app.core.rag.segment import segment


T = "t_pg_sync"


@pytest.fixture
async def engine():
    init_engine()
    yield
    await dispose_engine()


async def _make_doc() -> uuid.UUID:
    doc = uuid.uuid4()
    async with session_scope(T) as s:
        kb = (await s.execute(
            text("insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver) "
                 "values (gen_random_uuid(), :t, :name, '', 'm1') returning id"),
            {"t": T, "name": f"kb-{doc}"})).scalar()
        await s.execute(text(
            "insert into documents(id, tenant_id, kb_id, filename, storage_key, mime_type, size_bytes,"
            " content_hash, status, error_msg, failed_items)"
            " values (:id, :t, :kb, 'a.txt', 'k', 'text/plain', 1, 'h', 'uploading', '', '[]')"),
            {"id": doc, "t": T, "kb": kb})
    return doc


async def _drop_doc(doc: uuid.UUID) -> None:
    """删这条文档所在的知识库：文档和 chunks 随外键级联删。只删文档会把知识库留下。"""
    async with session_scope(T) as s:
        await s.execute(text(
            "delete from knowledge_bases where id = (select kb_id from documents where id = :d)"),
            {"d": doc})


def _write(doc: uuid.UUID, seq: int, content: str) -> ChunkWrite:
    cid = deterministic_uuid(str(doc), "child", str(seq * 100), content)
    return ChunkWrite(id=str(cid), doc_id=str(doc), content=content, embedding=[1.0],
                      metadata={"kb_id": "kb1", "kind": "child", "chunk_type": "text", "seq": seq,
                                "parent_seq": 0, "page_start": 1, "page_end": 1,
                                "text_offset": (seq * 100, seq * 100 + len(content))})


async def _rows(doc: uuid.UUID):
    async with session_scope(T) as s:
        return (await s.execute(text(
            "select seq, kind, parent_seq, tenant_id, vector_id, content_seg, tsv is not null, text_offset,"
            " text_length from chunks where doc_id = :d order by seq"), {"d": doc})).all()


async def test_apply_is_idempotent_and_derives_fts_columns(engine):
    doc = await _make_doc()
    try:
        backend = PgChunkSyncBackend(T)
        assert await backend.apply([_write(doc, 0, "GPU 配置说明"), _write(doc, 1, "电源功率")], []) == 2
        await backend.apply([_write(doc, 0, "GPU 配置说明"), _write(doc, 1, "电源功率")], [])   # 重跑
        rows = await _rows(doc)
        assert len(rows) == 2                                           # 同 id 再写不新增
        first = rows[0]
        assert first.kind == "child" and first.parent_seq == 0 and first.tenant_id == T
        assert first.vector_id == str(deterministic_uuid(str(doc), "child", "0", "GPU 配置说明"))
        assert first.content_seg == " ".join(segment("GPU 配置说明"))   # 与查询侧同一个分词器（方案 B）
        assert first[6] and (first[7], first[8]) == (0, 8)              # tsv 非空；偏移 0、长度 8
        new = _write(doc, 1, "电源额定功率")                                 # 内容变了 → 新 id，位置不变
        with pytest.raises(ValueError, match="先删旧行"):                     # 不删旧行直接写：拒绝
            await backend.apply([new], [])
        assert len(await _rows(doc)) == 2                                   # 事务已回滚，旧行原样在

        old = str(deterministic_uuid(str(doc), "child", "100", "电源功率"))
        await backend.apply([new], [old])                                   # 正确流程：旧 id 进 deletes
        rows = await _rows(doc)
        assert len(rows) == 2 and rows[1][0] == 1 and rows[1][5] == " ".join(segment("电源额定功率"))


    finally:
        await _drop_doc(doc)


async def test_deletes_remove_rows(engine):
    doc = await _make_doc()
    try:
        backend = PgChunkSyncBackend(T)
        await backend.apply([_write(doc, 0, "甲"), _write(doc, 1, "乙")], [])
        await backend.apply([], [str(deterministic_uuid(str(doc), "child", "0", "甲"))])
        rows = await _rows(doc)
        assert [r[0] for r in rows] == [1]
        await backend.apply([], [str(deterministic_uuid(str(doc), "child", "100", "乙"))])
        assert await _rows(doc) == []
    finally:
        await _drop_doc(doc)


async def test_other_tenant_cannot_see_rows(engine):
    doc = await _make_doc()
    try:
        await PgChunkSyncBackend(T).apply([_write(doc, 0, "内部资料")], [])
        async with session_scope("t_other") as s:
            n = (await s.execute(text("select count(*) from chunks where doc_id = :d"), {"d": doc})).scalar()
        assert n == 0                                                   # RLS 过滤，别的租户读不到
    finally:
        await _drop_doc(doc)
