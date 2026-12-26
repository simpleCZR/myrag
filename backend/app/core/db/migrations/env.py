"""Alembic env: async engine (asyncpg), same driver as the app.

Run from backend/:  alembic <command>
"""
import asyncio

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db.base import Base
from app.core.db import models  # noqa: F401  registers all tables

target_metadata = Base.metadata

def _migration_url() -> str:
    """迁移走 owner（超级用户）连接：建表不受 RLS 影响，数据迁移不受租户约束。
    应用走非超级角色，两者不共用账号。"""
    db = get_settings().database
    return db.migration_url or db.url

def run_migrations_offline():
    """Generate SQL without a DB connection (alembic upgrade --sql)."""
    context.configure(
        url=_migration_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection):
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations():
    connectable = create_async_engine(_migration_url(), poolclass=pool.NullPool)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online():
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

