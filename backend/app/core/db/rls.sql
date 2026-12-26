-- Tenant RLS for all 12 business tables.
-- FTS column/index is defined in the ORM (chunks.tsv, ix_chunks_tsv), not here.
--
-- Every table below carries tenant_id. The application must run
--   SET app.current_tenant = '<tenant_id>'        (session_scope does this)
-- before querying. With the setting unset, current_setting(..., true) is NULL,
-- the policy yields no rows: no tenant, no data.
--
-- FORCE ROW LEVEL SECURITY applies the policies to the table owner too.
-- Superusers bypass RLS in every case, so the application must not connect as
-- a superuser; use a dedicated non-superuser role. DDL in migrations is not
-- affected by RLS. Data statements in a migration run as the owner ARE subject
-- to the policies unless the migration sets app.current_tenant itself.
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY[
    'users','knowledge_bases','documents','chunks',
    'sessions','turns','tool_calls','agent_tasks','traces',
    'schema_registry','audit_logs','recycle'
  ] LOOP
    EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
    EXECUTE format($f$
      CREATE POLICY tenant_isolation_%1$s ON %1$s
      USING (tenant_id = current_setting('app.current_tenant', true))
      WITH CHECK (tenant_id = current_setting('app.current_tenant', true))
    $f$, t);
  END LOOP;
END $$;
