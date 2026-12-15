-- Tenant AND access-group checks enforced by PostgreSQL itself (Chapters 3 and 18).
-- PgVectorStore sets both settings inside each query's transaction.

DROP POLICY IF EXISTS tenant_isolation ON chunks;
CREATE POLICY tenant_and_acl ON chunks FOR SELECT
  USING (tenant_id = current_setting('app.tenant_id', true)
         AND acl_groups && string_to_array(current_setting('app.user_groups', true), ','));

-- Table owners bypass RLS. Run the API as a role that does not own the table
-- and can only read it; ingestion workers run as the owner and write.
--   GRANT SELECT ON chunks, documents TO raglab_api;
