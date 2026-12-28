"""langgraph checkpoint tables: checkpoint_migrations / checkpoints / checkpoint_blobs / checkpoint_writes

Revision ID: a1c4e7b9d2f6
Revises: e7c3a91b5d24

附录 F 第 4 步（3d-4b）。表结构逐字取自 langgraph-checkpoint-postgres 3.3.0 的 base.MIGRATIONS（v0-v9）的最终形态：
不重放 v4/v9 两条 ALTER，checkpoint_writes 直接带 task_path，checkpoint_blobs.blob 直接可空。
checkpoint_migrations 预填 v = 0..9，这样任何人误调 saver.setup() 时 range(10, 10) 为空，不会再建任何东西。
索引用普通 CREATE INDEX 而不是上游的 CONCURRENTLY：Alembic 在事务里跑，且新表为空，结果等价，索引名保持上游原名。
这四张表没有 tenant_id 列，也不加 RLS：上游用不带 schema 的表名，隔离靠 thread_id = f"{tenant_id}:{session_id}:{turn_id}" 精确匹配，
run_turn 自己拼 thread_id，不接用户输入。checkpoint_blobs 存消息全文，清理按 settings.agent.checkpoint_retention_days。
"""

from alembic import op

# revision identifiers, used by Alembic.
revision = 'a1c4e7b9d2f6'
down_revision = 'e7c3a91b5d24'
branch_labels = None
depends_on = None

_TABLES = ('checkpoint_writes', 'checkpoint_blobs', 'checkpoints', 'checkpoint_migrations')   # downgrade 的删除顺序，反着建


def upgrade() -> None:
    op.execute("CREATE TABLE checkpoint_migrations (v INTEGER PRIMARY KEY)")
    op.execute("INSERT INTO checkpoint_migrations (v) VALUES (0), (1), (2), (3), (4), (5), (6), (7), (8), (9)")
    op.execute("""
        CREATE TABLE checkpoints (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            parent_checkpoint_id TEXT,
            type TEXT,
            checkpoint JSONB NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{}',
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        )""")
    op.execute("""
        CREATE TABLE checkpoint_blobs (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            channel TEXT NOT NULL,
            version TEXT NOT NULL,
            type TEXT NOT NULL,
            blob BYTEA,
            PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
        )""")
    op.execute("""
        CREATE TABLE checkpoint_writes (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            channel TEXT NOT NULL,
            type TEXT,
            blob BYTEA NOT NULL,
            task_path TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        )""")
    op.execute("CREATE INDEX checkpoints_thread_id_idx ON checkpoints (thread_id)")
    op.execute("CREATE INDEX checkpoint_blobs_thread_id_idx ON checkpoint_blobs (thread_id)")
    op.execute("CREATE INDEX checkpoint_writes_thread_id_idx ON checkpoint_writes (thread_id)")


def downgrade() -> None:
    for table in _TABLES:
        op.execute(f"DROP TABLE {table}")
