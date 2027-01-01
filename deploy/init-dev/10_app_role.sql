-- 10_app_role.sql：postgres 镜像首次初始化数据卷时执行（psql 连到 POSTGRES_DB=ragdb）。只跑一次；重建卷才会再跑。
-- 迁移/测试角色 rag 由镜像按 POSTGRES_USER 创建（库属主、超级用户）；此处创建应用运行角色 rag_app 并授予最小权限。
-- rag 之后用 alembic 新建的表/序列，按默认权限自动授权给 rag_app。
-- app_pw 来自 docker-compose.dev.yml 的 postgres 服务环境变量 POSTGRES_APP_PASSWORD（deploy/.env），不落值
\getenv app_pw POSTGRES_APP_PASSWORD
CREATE ROLE rag_app LOGIN PASSWORD :'app_pw';
GRANT CONNECT ON DATABASE ragdb TO rag_app;
GRANT USAGE ON SCHEMA public TO rag_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO rag_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO rag_app;
ALTER DEFAULT PRIVILEGES FOR ROLE rag IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app;
ALTER DEFAULT PRIVILEGES FOR ROLE rag IN SCHEMA public
  GRANT USAGE, SELECT ON SEQUENCES TO rag_app;