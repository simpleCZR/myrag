"""tenant RLS + non-empty tenant_id constraint

Revision ID: b7e2c4d81a90
Revises: 35261a5d0d5d
"""

from alembic import op

revision = "b7e2c4d81a90"
down_revision = "35261a5d0d5d"
branch_labels = None
depends_on = None

# 迁移文件不引用应用代码，表名在这里固定一份。
TENANT_TABLES = (
    "users",
    "knowledge_bases",
    "documents",
    "chunks",
    "sessions",
    "turns",
    "tool_calls",
    "agent_tasks",
    "traces",
    "schema_registry",
    "audit_logs",
    "recycle",
)

_UPGRADE = """
DO $do$
DECLARE
    t text;
    tables text[] := ARRAY[__TABLES__];
BEGIN
    FOREACH t IN ARRAY tables LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);

        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation_%I ON %I', t, t);
        EXECUTE format(
            $f$CREATE POLICY tenant_isolation_%I ON %I
                USING (tenant_id = current_setting('app.current_tenant', true))
                WITH CHECK (tenant_id = current_setting('app.current_tenant', true))$f$,
            t, t);

        EXECUTE format('ALTER TABLE %I DROP CONSTRAINT IF EXISTS chk_tenant_id_not_empty', t);
        EXECUTE format(
            $f$ALTER TABLE %I ADD CONSTRAINT chk_tenant_id_not_empty
                CHECK (tenant_id <> '')$f$,
            t);
    END LOOP;
END
$do$;
"""

_DOWNGRADE = """
DO $do$
DECLARE
    t text;
    tables text[] := ARRAY[__TABLES__];
BEGIN
    FOREACH t IN ARRAY tables LOOP
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation_%I ON %I', t, t);
        EXECUTE format('ALTER TABLE %I DROP CONSTRAINT IF EXISTS chk_tenant_id_not_empty', t);
        EXECUTE format('ALTER TABLE %I NO FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I DISABLE ROW LEVEL SECURITY', t);
    END LOOP;
END
$do$;
"""


def _sql(template: str) -> str:
    # 不用 % 格式化：SQL 里有 PostgreSQL format() 的 %I，会被 Python 当成占位符。
    names = ", ".join("'%s'" % name for name in TENANT_TABLES)
    return template.replace("__TABLES__", names)


def upgrade() -> None:
    # 可重复执行：先 DROP IF EXISTS 再建。ENABLE / FORCE 重复执行不报错。
    op.execute(_sql(_UPGRADE))


def downgrade() -> None:
    # DISABLE 前必须先删策略，否则报错。
    op.execute(_sql(_DOWNGRADE))
