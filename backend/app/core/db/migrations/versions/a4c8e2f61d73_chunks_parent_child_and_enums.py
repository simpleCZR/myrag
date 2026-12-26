"""chunks 父/子块列 + doc_status 状态值 + turn_route.clarify + documents.failed_items

Revision ID: a4c8e2f61d73
Revises: b7e2c4d81a90

父块与子块都是 chunks 表里的行（子块进 FTS/向量，父块供 LLM 上下文）：
- kind / parent_seq：区分父子，子块指向父块 seq；唯一键从 (doc_id, seq) 变为 (doc_id, kind, seq)
- text_offset / text_length / page_end：按位回插与页码区间
- tsv 生成列重建：父块恒为空向量，结构上保证父块不进 FTS
枚举：doc_status 的 pending→uploading、ready→indexed，新增 indexing / partial；turn_route 新增 clarify。
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "a4c8e2f61d73"
down_revision = "b7e2c4d81a90"
branch_labels = None
depends_on = None

_TSV_ORIGINAL = "to_tsvector('simple', coalesce(content_seg, ''))"
_TSV_CHILD_ONLY = ("to_tsvector('simple',"
                   " CASE WHEN kind = 'child' THEN coalesce(content_seg, '') ELSE '' END)")


def upgrade() -> None:
    op.add_column("chunks", sa.Column("kind", sa.String(16), nullable=False, server_default="child"))
    op.add_column("chunks", sa.Column("parent_seq", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("text_offset", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("text_length", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("page_end", sa.Integer(), nullable=True))
    op.execute("ALTER TABLE chunks ADD CONSTRAINT chk_chunks_kind CHECK (kind IN ('parent', 'child'))")

    op.drop_constraint("uq_chunks_doc_id", "chunks", type_="unique")
    op.create_unique_constraint("uq_chunks_doc_kind_seq", "chunks", ["doc_id", "kind", "seq"])
    op.create_index("ix_chunks_doc_parent", "chunks", ["doc_id", "parent_seq"])

    # 生成列的表达式不能改，只能重建；DROP COLUMN 会连带删掉 ix_chunks_tsv。
    # 必须先有 kind 列再加 tsv：生成列只能引用排在它前面的列。
    op.drop_column("chunks", "tsv")
    op.add_column("chunks", sa.Column("tsv", postgresql.TSVECTOR,
                                      sa.Computed(_TSV_CHILD_ONLY, persisted=True), nullable=True))
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")

    op.add_column("documents", sa.Column("failed_items", postgresql.JSONB(),
                                        nullable=False, server_default="[]"))

    op.execute("ALTER TYPE doc_status RENAME VALUE 'pending' TO 'uploading'")
    op.execute("ALTER TYPE doc_status RENAME VALUE 'ready' TO 'indexed'")
    op.execute("ALTER TYPE doc_status ADD VALUE IF NOT EXISTS 'indexing' BEFORE 'indexed'")
    op.execute("ALTER TYPE doc_status ADD VALUE IF NOT EXISTS 'partial' BEFORE 'failed'")
    op.execute("ALTER TYPE turn_route ADD VALUE IF NOT EXISTS 'clarify'")


def downgrade() -> None:
    # 枚举值不能删：先把新增值的行归并到旧值，多余的标签会留在类型里。
    # 这里的 UPDATE / DELETE 必须用超级用户连接执行（表上有 FORCE RLS）。
    op.execute("UPDATE documents SET status = 'parsing' WHERE status = 'indexing'")
    op.execute("UPDATE documents SET status = 'failed'  WHERE status = 'partial'")
    op.execute("ALTER TYPE doc_status RENAME VALUE 'uploading' TO 'pending'")
    op.execute("ALTER TYPE doc_status RENAME VALUE 'indexed'  TO 'ready'")
    op.execute("UPDATE turns SET route = 'rag' WHERE route = 'clarify'")
    op.drop_column("documents", "failed_items")

    op.drop_index("ix_chunks_tsv", table_name="chunks", postgresql_using="gin")
    op.drop_column("chunks", "tsv")
    op.add_column("chunks", sa.Column("tsv", postgresql.TSVECTOR,
                                      sa.Computed(_TSV_ORIGINAL, persisted=True), nullable=True))
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")
    op.drop_index("ix_chunks_doc_parent", table_name="chunks")

    # 父块在旧模型里没有位置：(doc_id, seq) 会和子块冲突，只能丢弃。
    op.execute("DELETE FROM chunks WHERE kind = 'parent'")
    op.drop_constraint("uq_chunks_doc_kind_seq", "chunks", type_="unique")
    op.create_unique_constraint("uq_chunks_doc_id", "chunks", ["doc_id", "seq"])
    op.drop_constraint("chk_chunks_kind", "chunks", type_="check")
    for col in ("page_end", "text_length", "text_offset", "parent_seq", "kind"):
        op.drop_column("chunks", col)
