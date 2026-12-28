"""fts 标题词加权

Revision ID: f5d2dbaf7cf3
Revises: c3d7e9f1a2b4
Create Date: 2026-12-28 12:57:54.872612

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'f5d2dbaf7cf3'
down_revision = 'c3d7e9f1a2b4'
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.execute("alter table chunks drop column tsv")          # 生成列不能改表达式；依赖它的 ix_chunks_tsv 一起删
    op.add_column("chunks", sa.Column("header_seg", sa.Text(), nullable=True))
    op.execute("""
        alter table chunks add column tsv tsvector generated always as (
          case when kind = 'child' then
            setweight(to_tsvector('simple', coalesce(header_seg, '')), 'A') ||
            setweight(to_tsvector('simple', coalesce(content_seg, '')), 'B')
          else '' end
        ) stored
    """)
    op.execute("create index ix_chunks_tsv on chunks using gin (tsv)")


def downgrade() -> None:
    op.execute("alter table chunks drop column tsv")
    op.execute("""
        alter table chunks add column tsv tsvector generated always as (
          to_tsvector('simple', case when kind = 'child' then coalesce(content_seg, '') else '' end)
        ) stored
    """)
    op.execute("create index ix_chunks_tsv on chunks using gin (tsv)")
    op.drop_column("chunks", "header_seg")
