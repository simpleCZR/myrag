"""登录用的用户名查找函数

Revision ID: c3d7e9f1a2b4
Revises: a4c8e2f61d73

用户名全局唯一，但 users 表开了行级安全策略；登录发生在租户确定之前，应用账号不设租户去查 users 会一行都看不到。
业务请求又不能用不受策略约束的连接（红线 24，例外只给系统任务）。所以留一个最窄的入口：
- SECURITY DEFINER 函数，以属主身份执行；属主是超级用户，不受行级安全策略约束
- 只按用户名精确取一行，只返回登录要用的列；STABLE，只读
- 只授权给应用账号（database.url 里的用户名），对 PUBLIC 收回
"""
from alembic import op
from sqlalchemy.engine import make_url

from app.core.config.settings import get_settings

revision = "c3d7e9f1a2b4"
down_revision = "a4c8e2f61d73"
branch_labels = None
depends_on = None

_FN = "public.app_find_user_by_username(text)"

_CREATE = """
CREATE OR REPLACE FUNCTION public.app_find_user_by_username(p_username text)
RETURNS TABLE (id uuid, tenant_id varchar, username varchar, password_hash varchar,
              role varchar, created_at timestamptz)
LANGUAGE sql STABLE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT u.id, u.tenant_id, u.username, u.password_hash, u.role, u.created_at
    FROM public.users u
    WHERE u.username = p_username
$$
"""


def _app_role() -> str:
    role = make_url(get_settings().database.url).username
    if not role:
        raise RuntimeError("database.url 里没有用户名，无法给登录查找函数授权")
    return role


def upgrade() -> None:
    op.execute(_CREATE)
    op.execute(f"REVOKE ALL ON FUNCTION {_FN} FROM PUBLIC")
    op.execute(f'GRANT EXECUTE ON FUNCTION {_FN} TO "{_app_role()}"')


def downgrade() -> None:
    op.execute("DROP FUNCTION IF EXISTS public.app_find_user_by_username(text)")
