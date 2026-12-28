"""turns 增 status/prompt_ver/feedback/stop_reason/finished_at；删 agent_tasks；建 memories；工具调用表加 UNIQUE(turn_id, seq)

Revision ID: e7c3a91b5d24
Revises: f5d2dbaf7cf3

附录 F 第 2 步、D3。破坏性迁移：
- agent_tasks 整表删除，行数据不保留（有界循环以 turn 为单位，不再有跨 turn 任务）；
- 历史 turns 的 status 回填 completed：它们产生于固定管线时代，全部已收尾。
downgrade 只恢复结构，恢复不了数据。
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "e7c3a91b5d24"
down_revision = "f5d2dbaf7cf3"
branch_labels = None
depends_on = None

# 迁移文件不引用应用代码，名字在这里固定一份，与 Base 的命名约定一致。
_TC = "tool" + "_calls"
_UQ_TC = "uq_" + _TC + "_turn_id"
_SCOPE_SQL = "(scope = 'user' AND session_id IS NULL AND kb_id IS NULL) OR (scope = 'session' AND session_id IS NOT NULL AND kb_id IS NULL) OR (scope = 'kb' AND session_id IS NULL AND kb_id IS NOT NULL)"

_TURN_STATUS = ("running", "waiting_user", "completed", "failed", "cancelled")
_STOP_REASON = ("final", "forced", "interrupted", "failed", "cancelled")
_AGENT_TASK_STATUS = ("planning", "running", "waiting_user", "done", "failed", "cancelled")


def _rls_on(table: str) -> None:
    """与 b7e2c4d81a90 同一套：ENABLE + FORCE + tenant_isolation_<表> 策略 + 租户非空约束。可重复执行。"""
    who = "tenant_id = current_setting('app.current_tenant', true)"
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
    op.execute(f"CREATE POLICY tenant_isolation_{table} ON {table} USING ({who}) WITH CHECK ({who})")
    op.execute(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS chk_tenant_id_not_empty")
    op.execute(f"ALTER TABLE {table} ADD CONSTRAINT chk_tenant_id_not_empty CHECK (tenant_id <> '')")


def _rls_off(table: str) -> None:
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
    op.execute(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS chk_tenant_id_not_empty")
    op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")


def upgrade() -> None:
    # 1. 工具调用表：一轮内 (turn_id, seq) 唯一。库里有重复行时这里报错，是正确的失败方式。
    op.create_unique_constraint(_UQ_TC, _TC, ["turn_id", "seq"])

    # 2. 拆 agent_tasks：先解 turns 的外挂，再删表，最后删枚举类型（drop_table 不删类型）。
    op.drop_index("ix_turns_agent_task_id", table_name="turns")
    op.drop_constraint("fk_turns_agent_task_id_agent_tasks", "turns", type_="foreignkey")
    op.drop_column("turns", "agent_task_id")
    op.drop_table("agent_tasks")
    op.execute("DROP TYPE agent_task_status")

    # 3. turns 四列
    # add_column does not create enum types: create them first
    postgresql.ENUM("running", "waiting_user", "completed", "failed", "cancelled",
                name="turn_status").create(op.get_bind(), checkfirst=True)
    postgresql.ENUM("final", "forced", "interrupted", "failed", "cancelled",
                name="turn_stop_reason").create(op.get_bind(), checkfirst=True)
    op.add_column("turns", sa.Column(
        "status", sa.Enum(*_TURN_STATUS, name="turn_status"), nullable=False, server_default="running"))
    # turns 上有 FORCE RLS。连接若不是超级用户，UPDATE 会被策略静默过滤成 0 行，
    # row_security=off 让这种情况直接报错，而不是留下一表 running。
    op.execute("SET LOCAL row_security = off")
    op.execute("UPDATE turns SET status = 'completed'")
    op.alter_column("turns", "status", server_default=None)
    op.add_column("turns", sa.Column("prompt_ver", sa.String(64), nullable=True))
    op.add_column("turns", sa.Column("feedback", postgresql.JSONB(), nullable=True))
    op.add_column("turns", sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("turns", sa.Column(
        "stop_reason", sa.Enum(*_STOP_REASON, name="turn_stop_reason"), nullable=True))

    # 4. memories（6-5）：自建表，RLS 与其余 12 张同一套
    op.create_table(
        "memories",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("scope", sa.Enum("user", "session", "kb", name="memory_scope"), nullable=False),
        sa.Column("kind", sa.Enum("fact", "preference", "summary", name="memory_kind"), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("session_id", sa.UUID(), nullable=True),
        sa.Column("kb_id", sa.UUID(), nullable=True),
        sa.Column("source_turn_id", sa.UUID(), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name=op.f("fk_memories_user_id_users"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], name=op.f("fk_memories_session_id_sessions"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["kb_id"], ["knowledge_bases.id"], name=op.f("fk_memories_kb_id_knowledge_bases"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_turn_id"], ["turns.id"], name=op.f("fk_memories_source_turn_id_turns"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memories")),
        sa.CheckConstraint(_SCOPE_SQL, name="chk_memories_scope"),
    )
    op.create_index(op.f("ix_memories_tenant_id"), "memories", ["tenant_id"], unique=False)
    op.create_index(op.f("ix_memories_user_id"), "memories", ["user_id"], unique=False)
    op.create_index(op.f("ix_memories_source_turn_id"), "memories", ["source_turn_id"], unique=False)
    _rls_on("memories")


def downgrade() -> None:
    _rls_off("memories")
    op.drop_table("memories")
    op.execute("DROP TYPE memory_scope")
    op.execute("DROP TYPE memory_kind")

    op.drop_column("turns", "finished_at")
    for col in ("stop_reason", "feedback", "prompt_ver", "status"):
        op.drop_column("turns", col)
    op.execute("DROP TYPE turn_stop_reason")
    op.execute("DROP TYPE turn_status")

    # agent_tasks 按基线迁移 35261a5d0d5d 原样重建（只有结构）
    op.create_table(
        "agent_tasks",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("session_id", sa.UUID(), nullable=False),
        sa.Column("goal", sa.Text(), nullable=False),
        sa.Column("plan", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("status", sa.Enum(*_AGENT_TASK_STATUS, name="agent_task_status"), nullable=False),
        sa.Column("step_cursor", sa.Integer(), nullable=False),
        sa.Column("context", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("error_msg", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], name=op.f("fk_agent_tasks_session_id_sessions"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_agent_tasks")),
    )
    op.create_index(op.f("ix_agent_tasks_session_id"), "agent_tasks", ["session_id"], unique=False)
    op.create_index(op.f("ix_agent_tasks_tenant_id"), "agent_tasks", ["tenant_id"], unique=False)
    _rls_on("agent_tasks")
    op.add_column("turns", sa.Column("agent_task_id", sa.UUID(), nullable=True))
    op.create_foreign_key("fk_turns_agent_task_id_agent_tasks", "turns", "agent_tasks",
        ["agent_task_id"], ["id"], ondelete="SET NULL")
    op.create_index("ix_turns_agent_task_id", "turns", ["agent_task_id"], unique=False)

    op.drop_constraint(_UQ_TC, _TC, type_="unique")
