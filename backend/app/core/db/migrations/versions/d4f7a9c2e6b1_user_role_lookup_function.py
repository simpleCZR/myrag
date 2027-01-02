"""用户角色回查函数：每个请求核对令牌里的用户仍在、角色以库为准

Revision ID: d4f7a9c2e6b1
Revises: c9f1d3e6a8b2

令牌里的 role 是签发那一刻的快照：改角色或删用户后，旧令牌到过期前仍按旧角色生效。
业务请求不能用不受策略约束的连接（红线 24），所以照 app_find_user_by_username 再开一个最窄入口：
- SECURITY DEFINER 函数，以属主身份执行；按 (tenant_id, id) 精确取一行
- 只返回 id / tenant_id / role，不返回 password_hash；STABLE，只读
- 只授权给应用账号（database.url 里的用户名），对 PUBLIC 收回
"""
from alembic import op
from sqlalchemy.engine import make_url

from app.core.config.settings import get_settings

revision = "d4f7a9c2e6b1"
down_revision = "c9f1d3e6a8b2"
branch_labels = None
depends_on = None

_FN = "public.app_find_user_by_id(varchar, uuid)"

_CREATE = """
CREATE OR REPLACE FUNCTION public.app_find_user_by_id(p_tenant_id varchar, p_id uuid)
RETURNS TABLE (id uuid, tenant_id varchar, role varchar)
LANGUAGE sql STABLE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT u.id, u.tenant_id, u.role
    FROM public.users u
    WHERE u.tenant_id = p_tenant_id AND u.id = p_id
$$
"""

def _app_role() -> str:
    role = make_url(get_settings().database.url).username
    if not role:
        raise RuntimeError("database.url 里没有用户名，无法给用户角色回查函数授权")
    return role

def upgrade() -> None:
    op.execute(_CREATE)
    op.execute(f"REVOKE ALL ON FUNCTION {_FN} FROM PUBLIC")
    op.execute(f'GRANT EXECUTE ON FUNCTION {_FN} TO "{_app_role()}"')

def downgrade() -> None:
    op.execute("DROP FUNCTION IF EXISTS public.app_find_user_by_id(varchar, uuid)")
