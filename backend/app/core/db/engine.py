"""async engine + session 工厂；URL 来自三级覆盖链（M01），业务代码不碰 provider。

session_scope 请求语义：
- 每请求一 session，异常回滚（M09 事务语义在服务层叠加）
- 传入 tenant_id 时：设置 tenant 上下文（写盖章）+ SET app.current_tenant（RLS 读过滤）
"""
from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config.settings import get_settings
from app.core.db.tenant_ctx import clear_tenant, set_tenant
from contextlib import asynccontextmanager

def build_engine(echo: bool | None = None) -> AsyncEngine:
    settings = get_settings()
    return create_async_engine(
        settings.database.url,          # postgresql+asyncpg://...
        echo=False,   # DatabaseConfig 没有 echo 字段；生产不靠 echo，排障用日志器
        pool_size=settings.database.pool_size,
        max_overflow=settings.database.max_overflow,
        pool_pre_ping=True,
    )


# 全局单例由 lifespan 创建/销毁；模块级不做，避免 import 副作用（测试友好）
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def init_engine() -> async_sessionmaker[AsyncSession]:
    global _engine, _session_factory
    _engine = build_engine()
    _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
    return _session_factory


async def dispose_engine() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = _session_factory = None


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        raise RuntimeError("engine not initialized; call init_engine() in lifespan")
    return _session_factory

@asynccontextmanager
async def session_scope(
    tenant_id: str | None = None,
) -> AsyncIterator[AsyncSession]:
    factory = get_session_factory()
    stamped = tenant_id is not None
    if stamped:
        set_tenant(tenant_id)  # ORM 写盖章
    try:
        async with factory() as session:
            if stamped:
                # RLS 读过滤。SET 不接受绑定参数，必须走 set_config()。
                # 第三个参数 true = 事务级，提交/回滚即失效，连接池复用不会串租户。
                await session.execute(
                    text("select set_config('app.current_tenant', :t, true)"),
                    {"t": tenant_id},
                )
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
    finally:
        if stamped:
            clear_tenant()

