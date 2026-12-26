from sqlalchemy import UniqueConstraint

from app.core.db import models  # noqa: F401
from app.core.db.base import Base

EXPECTED_TABLES = {
    "users", "knowledge_bases", "documents", "chunks",
    "sessions", "turns", "tool_calls", "agent_tasks", "traces",
    "schema_registry", "audit_logs", "recycle",
}

FK_EXPECTATIONS = {
    # (子表, 列): (父表, ondelete)
    ("documents", "kb_id"): ("knowledge_bases", "CASCADE"),
    ("chunks", "doc_id"): ("documents", "CASCADE"),
    ("turns", "session_id"): ("sessions", "CASCADE"),
    ("turns", "agent_task_id"): ("agent_tasks", "SET NULL"),
    ("tool_calls", "turn_id"): ("turns", "CASCADE"),
    ("agent_tasks", "session_id"): ("sessions", "CASCADE"),
    ("traces", "turn_id"): ("turns", "SET NULL"),
}


def test_all_tables_registered():
    assert set(Base.metadata.tables) == EXPECTED_TABLES


def test_every_table_has_tenant_id():
    for name, table in Base.metadata.tables.items():
        assert "tenant_id" in table.columns, f"{name} 缺 tenant_id（RLS 前提）"


def test_fk_ondelete_policy():
    for (child, col), (parent, action) in FK_EXPECTATIONS.items():
        fk = next(f for f in Base.metadata.tables[child].foreign_keys
                  if f.parent.name == col)
        assert fk.column.table.name == parent
        assert fk.ondelete == action, f"{child}.{col} ondelete 应为 {action}"


def test_chunks_unique_doc_kind_seq():
    cons = [c for c in Base.metadata.tables["chunks"].constraints
            if isinstance(c, UniqueConstraint)]
    assert any({c2.name for c2 in c.columns} == {"doc_id", "kind", "seq"} for c in cons)


def test_doc_status_values():
    # 与迁移 a4c8e2f61d73 的库端枚举一致；没有 deleted
    assert [s.value for s in models.DocStatus] == [
        "uploading", "parsing", "indexing", "indexed", "partial", "failed"]


def test_turn_route_values():
    assert [r.value for r in models.TurnRoute] == [
        "rag", "structured", "agent", "chitchat", "clarify"]



def test_all_relationships_raise_on_lazy():
    from sqlalchemy import inspect as sa_inspect
    for cls in (models.Document, models.Chunk, models.ChatSession,
                models.Turn, models.ToolCall, models.AgentTask,
                models.KnowledgeBase):
        for rel in sa_inspect(cls).relationships:
            assert rel.lazy == "raise", f"{cls.__name__}.{rel.key} lazy 应为 raise"



def test_deleted_status_absent():
    assert not hasattr(models.DocStatus, "deleted")
