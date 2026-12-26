"""kb 归属校验（需要 PG 运行）：本租户查得到，别的租户查不到，按 40401 返回。"""

import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.deps import kb_owned
from app.api.errors import ApiError
from app.core.config.constants import ErrorCode
from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine, set_tenant
from app.core.db.tenant_ctx import clear_tenant

TENANTS = ("api-t1", "api-t2")


def _run(coro):
    return asyncio.run(coro)


async def _cleanup() -> None:
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("delete from knowledge_bases where tenant_id = any(:t)"),
                               {"t": list(TENANTS)})
    finally:
        await engine.dispose()


async def _seed() -> dict[str, uuid.UUID]:
    engine = create_async_engine(get_settings().database.migration_url)
    ids = {}
    try:
        async with engine.begin() as conn:
            for t in TENANTS:
                res = await conn.execute(text(
                    "insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver)"
                    " values (gen_random_uuid(), :t, 'kb', '', 'fake-v1') returning id"),
                    {"t": t})
                ids[t] = res.scalar()
    finally:
        await engine.dispose()
    return ids


@pytest.fixture
def kb_ids() -> dict[str, uuid.UUID]:
    _run(_cleanup())
    ids = _run(_seed())
    init_engine()
    yield ids
    clear_tenant()
    _run(dispose_engine())
    _run(_cleanup())


async def test_own_tenant_kb_is_found(kb_ids):
    set_tenant("api-t1")
    row = await kb_owned(kb_ids["api-t1"])
    assert row.name == "kb" and row.embed_model_ver == "fake-v1"


async def test_other_tenant_kb_is_40401(kb_ids):
    set_tenant("api-t1")                        # 以 api-t1 的身份去查 api-t2 的库
    with pytest.raises(ApiError) as e:
        await kb_owned(kb_ids["api-t2"])
    assert e.value.code == ErrorCode.NOT_FOUND and e.value.status == 404
