"""checkpoint 保留期清扫（需要 PG 的 checkpoint 表）：轮次已结束且过了保留期 → 三张表一起删；轮次行已不存在（孤儿）→ 删；
还在跑的轮次、保留期内的已结束轮次 → 不动。dev 库里别的租户的孤儿也会被这一轮顺手清掉（它们本来就是垃圾）。"""
from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.db.models import ChatSession, ToolCall, Trace, Turn
from app.core.db.tenant_ctx import clear_tenant
from app.core.services import checkpoint_cleanup as mod
from app.core.services.agent_chat import thread_id_for
from app.core.services.chat import start_turn

TENANT = "ckpt-t1"
RETENTION = timedelta(days=7)

async def _sql(stmt: str, params: dict | None = None, *, fetch: bool = False):
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            res = await conn.execute(text(stmt), params or {})
            return [r[0] for r in res.all()] if fetch else None
    finally:
        await engine.dispose()

async def _cleanup() -> None:
    for model in (Trace, ToolCall, Turn, ChatSession):
        await _sql(f"delete from {model.__tablename__} where tenant_id = :t", {"t": TENANT})
    for table in mod.TABLES:                        # checkpoint 表没有 tenant_id：按 thread_id 前缀删本租户的
        await _sql(f"delete from {table} where thread_id like :p", {"p": f"{TENANT}:%"})

@pytest.fixture
async def env():
    await _cleanup()
    init_engine()
    try:
        yield
    finally:
        clear_tenant()
        await dispose_engine()
        await _cleanup()

async def _seed(session_id, turn_id, *, checkpoints=2, blobs=3, writes=4) -> str:
    """按 LangGraph 的键给一个 thread 造行；checkpoint JSONB NOT NULL，blob 可空，writes.blob NOT NULL。"""
    tid = thread_id_for(TENANT, session_id, turn_id)
    for i in range(checkpoints):
        await _sql("insert into checkpoints (thread_id, checkpoint_id, checkpoint) values (:t, :c, '{}')",
                   {"t": tid, "c": f"c{i}"})
    for i in range(blobs):
        await _sql("insert into checkpoint_blobs (thread_id, channel, version, type) values (:t, :c, '1', 'msgpack')",
                   {"t": tid, "c": f"ch{i}"})
    for i in range(writes):
        await _sql("insert into checkpoint_writes (thread_id, checkpoint_id, task_id, idx, channel, blob)"
                   " values (:t, 'c0', :w, 0, 'x', decode('00', 'hex'))", {"t": tid, "w": f"w{i}"})
    return tid

async def _mine() -> list[str]:
    return [t for t in await mod.scan_stale(retention=RETENTION) if t.startswith(f"{TENANT}:")]

async def test_purge_removes_expired_and_orphans_keeps_live_and_fresh(env):
    plans = [await start_turn(TENANT, user_id=None, session_id=None, query=f"q{i}") for i in range(4)]
    old, fresh, orphan, running = plans
    await _sql("update turns set status = 'completed', finished_at = now() - interval '8 days' where id = :t", {"t": old.turn_id})
    await _sql("update turns set status = 'completed', finished_at = now() - interval '1 day' where id = :t", {"t": fresh.turn_id})
    await _sql("delete from turns where id = :t", {"t": orphan.turn_id})          # 孤儿：行没了，checkpoint 还在
    tids = [await _seed(p.session_id, p.turn_id) for p in plans]                  # running 那个还是 running / finished_at 空

    assert await _mine() == sorted([tids[0], tids[2]])                           # 过期的 + 孤儿
    await mod.run_once(retention=RETENTION)                                      # 返回值含别的租户孤儿，不断言
    assert await _mine() == []                                                    # 再扫：本租户已无可删
    for table, n in (("checkpoints", 2), ("checkpoint_blobs", 3), ("checkpoint_writes", 4)):
        assert await _sql(f"select count(*) from {table} where thread_id = :t", {"t": tids[1]}, fetch=True) == [n]   # 保留期内：不动
        assert await _sql(f"select count(*) from {table} where thread_id = :t", {"t": tids[3]}, fetch=True) == [n]   # 还在跑：不动
        assert await _sql(f"select count(*) from {table} where thread_id in (:a, :c)", {"a": tids[0], "c": tids[2]}, fetch=True) == [0]
