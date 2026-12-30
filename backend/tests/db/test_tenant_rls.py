"""库侧租户隔离（需要 PG 运行）。"""

import asyncio

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.schema import CheckConstraint

from app.core.config.settings import get_settings
from app.core.db import models  # noqa: F401 registers all tables
from app.core.db.base import Base

TENANT_TABLES = frozenset(
    {
        "users",
        "knowledge_bases",
        "documents",
        "chunks",
        "sessions",
        "turns",
        "tool_calls",
        "memories",
        "traces",
        "schema_registry",
        "audit_logs",
        "recycle",
        "fts_df_stats",
    }
)


def _run(coro):
    return asyncio.run(coro)


def _db():
    return get_settings().database


async def _query(sql: str, url: str) -> set[str]:
    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:
            rows = (await conn.execute(text(sql))).all()
    finally:
        await engine.dispose()
    return {r[0] for r in rows}


async def _insert(url: str, tenant_id: str) -> None:
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "insert into knowledge_bases"
                    "(id, tenant_id, name, description, embed_model_ver) "
                    "values (gen_random_uuid(), :tenant_id, 'kb', 'd', 'm1')"
                ),
                {"tenant_id": tenant_id},
            )
    finally:
        await engine.dispose()


def test_orm_metadata_declares_the_constraint() -> None:
    for name in TENANT_TABLES:
        table = Base.metadata.tables[name]
        names = {c.name for c in table.constraints if isinstance(c, CheckConstraint)}
        assert "chk_tenant_id_not_empty" in names, name


def test_every_tenant_table_has_policy() -> None:
    rows = _run(
        _query(
            "select tablename from pg_policies "
            "where schemaname = 'public' and policyname like 'tenant_isolation_%'",
            _db().url,
        )
    )
    assert rows == TENANT_TABLES


def test_rls_is_forced_on_every_tenant_table() -> None:
    # FORCE 标记在 pg_class 里，pg_tables 视图没有这一列。
    rows = _run(
        _query(
            "select c.relname from pg_class c "
            "join pg_namespace n on n.oid = c.relnamespace "
            "where n.nspname = 'public' and c.relkind = 'r' "
            "and c.relrowsecurity and c.relforcerowsecurity",
            _db().url,
        )
    )
    assert rows == TENANT_TABLES


def test_every_tenant_table_has_non_empty_constraint() -> None:
    rows = _run(
        _query(
            "select conrelid::regclass::text from pg_constraint "
            "where conname = 'chk_tenant_id_not_empty' and contype = 'c'",
            _db().url,
        )
    )
    assert rows == TENANT_TABLES


def test_empty_tenant_write_is_rejected_by_constraint() -> None:
    # 超级用户不受 RLS 约束，语句才能走到 CHECK 约束。
    with pytest.raises(IntegrityError, match="chk_tenant_id_not_empty"):
        _run(_insert(_db().migration_url, ""))


def test_write_without_tenant_is_rejected_by_rls() -> None:
    # 应用账号不设租户，tenant_id 合法也写不进去。
    with pytest.raises(ProgrammingError, match="row-level security policy"):
        _run(_insert(_db().url, "t1"))
