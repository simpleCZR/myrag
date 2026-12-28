"""Builtin tools against a real PG (RLS): kb visibility and listing are tenant-scoped;
another tenant's kb and a nonexistent one are indistinguishable to the model."""

import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine, set_tenant
from app.core.db.tenant_ctx import clear_tenant
from app.core.mcp import builtin as b

TENANTS = ("builtin-t1", "builtin-t2")


def _run(coro):
    return asyncio.run(coro)


async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("delete from knowledge_bases where tenant_id = any(:t)"),
                               {"t": list(TENANTS)})
    finally:
        await engine.dispose()


async def _seed() -> dict[str, uuid.UUID]:
    engine = create_async_engine(get_settings().database.migration_url)
    ids = {}
    try:
        async with engine.begin() as conn:
            for t in TENANTS:
                res = await conn.execute(text(
                    "insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver)"
                    " values (gen_random_uuid(), :t, 'kb', '', 'fake-v1') returning id"),
                    {"t": t})
                ids[t] = res.scalar()
    finally:
        await engine.dispose()
    return ids


@pytest.fixture
def kb_ids() -> dict[str, uuid.UUID]:
    _run(_cleanup())
    ids = _run(_seed())
    init_engine()
    yield ids
    clear_tenant()
    _run(dispose_engine())
    _run(_cleanup())


async def test_kb_visible_true_for_own_tenant(kb_ids):
    set_tenant("builtin-t1")
    assert await b.kb_visible(str(kb_ids["builtin-t1"]), "builtin-t1") is True


async def test_kb_visible_false_for_other_unknown_and_malformed(kb_ids):
    set_tenant("builtin-t1")
    own = kb_ids["builtin-t1"]
    assert await b.kb_visible(str(kb_ids["builtin-t2"]), "builtin-t1") is False   # another tenant's
    assert await b.kb_visible(str(uuid.uuid4()), "builtin-t1") is False           # nonexistent -> same answer
    assert await b.kb_visible("not-a-uuid", "builtin-t1") is False                # malformed, no exception
    assert await b.kb_visible(str(own), "builtin-t1") is True                      # control: the row is there


async def test_kb_visible_honours_explicit_tenant_argument(kb_ids):
    set_tenant("builtin-t1")                                   # context says t1 ...
    assert await b.kb_visible(str(kb_ids["builtin-t2"]), "builtin-t2") is True   # ... but the argument decides


async def test_list_knowledge_bases_shows_only_own_tenant(kb_ids):
    set_tenant("builtin-t2")
    out = await b.list_knowledge_bases()
    assert str(kb_ids["builtin-t2"]) in out
    assert str(kb_ids["builtin-t1"]) not in out


async def test_knowledge_search_on_foreign_kb_returns_text_without_retrieving(kb_ids, monkeypatch):
    set_tenant("builtin-t1")

    def never(*a, **k):                                        # retriever must not even be built
        raise AssertionError("build_retriever called for an invisible kb")

    monkeypatch.setattr("app.core.services.chat.build_retriever", never)
    foreign = str(kb_ids["builtin-t2"])
    out = await b.knowledge_search("q", foreign)
    assert foreign in out and "list_knowledge_bases" in out
