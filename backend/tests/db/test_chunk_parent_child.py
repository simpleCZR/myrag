"""库侧：父/子块列、父块不进 FTS、状态枚举值（需要 PG 运行且已 alembic upgrade head）。"""

import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings


def _su() -> str:
    # 超级用户连接：表上有 FORCE RLS，普通账号跨租户读写会被拦
    return get_settings().database.migration_url


KB_SQL = text("insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver)"
              " values (:id, :t, 'pc', '', 'm1')")
DOC_SQL = text("insert into documents(id, tenant_id, kb_id, filename, storage_key, mime_type, size_bytes,"
               " content_hash, status, error_msg, failed_items)"
               " values (:id, :t, :kb, 'a.txt', 'k', 'text/plain', 1, 'h', 'partial', '', :fi)")
CHUNK_SQL = text("insert into chunks(id, tenant_id, doc_id, chunk_type, kind, seq, parent_seq, content,"
                 " token_count, content_seg, text_offset, text_length, page_no, page_end, metadata)"
                 " values (gen_random_uuid(), :t, :doc, 'text', :kind, :seq, :ps, :c, 0, :c, 0, :n, 1, 1, '{}')")


def test_parent_and_child_chunks_coexist_and_only_child_is_searchable() -> None:
    async def scenario() -> None:
        t, kb, doc = "t-pc", uuid.uuid4(), uuid.uuid4()
        engine = create_async_engine(_su())
        try:
            async with engine.begin() as conn:
                await conn.execute(KB_SQL, {"id": kb, "t": t})
                await conn.execute(DOC_SQL, {"id": doc, "t": t, "kb": kb,
                                             "fi": '[{"type":"image","id":"x"}]'})
                await conn.execute(CHUNK_SQL, {"t": t, "doc": doc, "kind": "parent", "seq": 0, "ps": None,
                                               "c": "GPU 配置 与 分词", "n": 8})
                await conn.execute(CHUNK_SQL, {"t": t, "doc": doc, "kind": "child", "seq": 0, "ps": 0,
                                               "c": "GPU 配置", "n": 4})

                rows = (await conn.execute(text(
                    "select kind, parent_seq, tsv::text from chunks where doc_id = :doc order by kind"),
                    {"doc": doc})).all()
                assert [r.kind for r in rows] == ["child", "parent"]   # 父子各自 seq=0 可共存
                child, parent = rows
                assert child.parent_seq == 0 and parent.parent_seq is None
                assert child.tsv != ""       # 子块有词位
                assert parent.tsv == ""      # 父块恒为空向量

                fi = (await conn.execute(text("select failed_items from documents where id = :id"),
                                         {"id": doc})).scalar()
                assert fi == [{"type": "image", "id": "x"}]

                with pytest.raises(IntegrityError, match="uq_chunks_doc_kind_seq"):
                    async with conn.begin_nested():
                        await conn.execute(CHUNK_SQL, {"t": t, "doc": doc, "kind": "parent", "seq": 0,
                                                       "ps": None, "c": "dup", "n": 3})
                await conn.execute(text("delete from knowledge_bases where id = :id"), {"id": kb})
        finally:
            await engine.dispose()

    asyncio.run(scenario())


def test_status_and_route_labels() -> None:
    async def labels(typ: str) -> list[str]:
        engine = create_async_engine(_su())
        try:
            async with engine.connect() as conn:
                return list((await conn.execute(text(
                    "select enumlabel from pg_enum e join pg_type t on t.oid = e.enumtypid"
                    " where t.typname = :t order by e.enumsortorder"), {"t": typ})).scalars().all())
        finally:
            await engine.dispose()

    assert asyncio.run(labels("doc_status")) == [
        "uploading", "parsing", "indexing", "indexed", "partial", "failed"]
    assert asyncio.run(labels("turn_route")) == ["rag", "structured", "agent", "chitchat", "clarify"]
