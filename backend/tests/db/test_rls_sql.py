from pathlib import Path
from app.core.db.base import Base
from app.core.db import models  # noqa: F401  registers all tables


SQL = (Path(__file__).resolve().parents[2] / "app/core/db/rls.sql").read_text("utf-8")

RLS_TABLES = [
    "users", "knowledge_bases", "documents", "chunks",
    "sessions", "turns", "tool_calls", "agent_tasks", "traces",
    "schema_registry", "audit_logs", "recycle",
]


def test_rls_covers_all_business_tables():
    for t in RLS_TABLES:
        assert f"'{t}'" in SQL, f"rls.sql 未覆盖 {t}"


def test_rls_enable_force_policy_per_table():
    # 策略名是 DO 块运行时 format 拼接的，文件里只有模板；
    # 静态检查改为：模板 + 表清单（表清单完整性由 test_rls_covers_all_business_tables 保证）
    assert "ENABLE ROW LEVEL SECURITY" in SQL
    assert "FORCE ROW LEVEL SECURITY" in SQL
    assert "CREATE POLICY tenant_isolation_%1$s ON %1$s" in SQL
    assert "current_setting('app.current_tenant', true)" in SQL



def test_fts_column_and_index_present():
    """FTS is defined in the ORM: generated column chunks.tsv over content_seg,
    plus a GIN index ix_chunks_tsv (what fts.py queries)."""
    chunks = Base.metadata.tables["chunks"]
    tsv = chunks.c.tsv
    assert tsv.computed is not None
    assert "to_tsvector('simple', coalesce(content_seg, ''))" == str(tsv.computed.sqltext)
    assert tsv.computed.persisted is True
    idx = {i.name: i for i in chunks.indexes}
    assert "ix_chunks_tsv" in idx
    assert idx["ix_chunks_tsv"].dialect_kwargs["postgresql_using"] == "gin"

