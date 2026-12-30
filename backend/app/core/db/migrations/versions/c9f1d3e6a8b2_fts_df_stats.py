"""fts_df_stats：每租户 df 物化（idf 排序路 a′，§9.4）。纯增量，不动现有表。

Revision ID: c9f1d3e6a8b2
Revises: a1c4e7b9d2f6

一租户一行：tenant_id 主键；df = 词元 → 含该词元的子块数（ts_stat 的 ndistinct）。
有 tenant_id 列，照 b7e2c4d81a90 的口径：ENABLE + FORCE RLS、policy tenant_isolation_*、tenant_id 非空约束。
迁移文件不引用应用代码；列定义与 models.FtsDfStat 一致，由 tests/db/test_fts_df_stats_orm.py 对账。
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.elements import conv

revision = "c9f1d3e6a8b2"
down_revision = "a1c4e7b9d2f6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "fts_df_stats",
        sa.Column("tenant_id", sa.String(64), primary_key=True),
        sa.Column("ndoc_total", sa.Integer(), nullable=False),
        sa.Column("df", postgresql.JSONB(), nullable=False),
        sa.Column("built_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("stale", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.CheckConstraint("tenant_id <> ''", name=conv("chk_tenant_id_not_empty")),
    )
    op.execute("ALTER TABLE fts_df_stats ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE fts_df_stats FORCE ROW LEVEL SECURITY")
    op.execute(
        "CREATE POLICY tenant_isolation_fts_df_stats ON fts_df_stats "
        "USING (tenant_id = current_setting('app.current_tenant', true)) "
        "WITH CHECK (tenant_id = current_setting('app.current_tenant', true))"
    )


def downgrade() -> None:
    op.drop_table("fts_df_stats")
