"""checkpoint 保留期清扫（§3.5.6，附录 F 第 4 步）：checkpoint 三张表没有 tenant_id、不加 RLS，
隔离靠 thread_id = f"{tenant_id}:{session_id}:{turn_id}" 精确匹配，行随轮次累积，不清只增不减。
checkpoint_blobs 存消息全文（问题、工具输出），保留期 = agent.checkpoint_retention_days。

- 候选 thread 两类：轮次已结束且 finished_at 早于 cutoff；轮次行已不存在（孤儿：测试清理、手工删行）。
  running / waiting_user 的轮次永远不碰：行在、finished_at 为空。
- 扫描和删除都跨租户：migration_url、一条固定 SELECT、三条固定 DELETE——红线 24 的第三个例外
  （另两处：对账、审批超时扫描），只碰 LangGraph 自己的表，不碰业务表。
- 删除顺序 writes → blobs → checkpoints（和迁移 downgrade 一样），一批一个事务。
- 扫描按 regexp 拆 thread_id，用不上 *_thread_id_idx，是全表扫；表大了再改成 turns 驱动的两条。
- redis 多副本用 RedisLock；local 单进程不需要。
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.queue.redis import RedisLock

logger = logging.getLogger(__name__)
BATCH = 100                      # 一轮最多删多少个 thread
TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints")   # 删除顺序，和迁移 downgrade 一样

SCAN_SQL = text("""
    SELECT c.thread_id
    FROM checkpoints c
    LEFT JOIN turns t ON t.id::text = regexp_replace(c.thread_id, '.*:', '')
    WHERE t.id IS NULL
       OR (t.finished_at IS NOT NULL AND t.finished_at < :since)
    GROUP BY c.thread_id
    ORDER BY c.thread_id
    LIMIT :limit""")
DELETE_SQL = {t: text(f"delete from {t} where thread_id in :ids").bindparams(bindparam("ids", expanding=True))
              for t in TABLES}

def cutoff(retention: timedelta, now: datetime | None = None) -> datetime:
    """finished_at 早于这个时刻的轮次，checkpoint 就过期了。"""
    return (now or datetime.now(timezone.utc)) - retention

def _migration_url() -> str:
    url = get_settings().database.migration_url
    if not url:
        raise RuntimeError("checkpoint 清扫需要 database.migration_url：三张表没有 tenant_id，只能用不受 RLS 约束的角色")
    return url

async def scan_stale(*, retention: timedelta | None = None, now: datetime | None = None,
                     limit: int = BATCH) -> list[str]:
    """跨租户只读扫描：轮次已结束且过了保留期、或轮次行已不存在的 thread。最多 limit 个。"""
    if retention is None:
        retention = timedelta(days=get_settings().agent.checkpoint_retention_days)
    engine = create_async_engine(_migration_url())
    try:
        async with engine.connect() as conn:
            rows = await conn.execute(SCAN_SQL, {"since": cutoff(retention, now), "limit": limit})
            return [r[0] for r in rows.all()]
    finally:
        await engine.dispose()

async def purge_threads(thread_ids: list[str]) -> int:
    """三张表按顺序删，一个事务；返回删了几行。空列表不连库。"""
    if not thread_ids:
        return 0
    engine = create_async_engine(_migration_url())
    removed = 0
    try:
        async with engine.begin() as conn:
            for table in TABLES:
                removed += (await conn.execute(DELETE_SQL[table], {"ids": list(thread_ids)})).rowcount
    finally:
        await engine.dispose()
    return removed

async def run_once(*, lock: RedisLock | None = None, limit: int = BATCH,
                   retention: timedelta | None = None) -> int:
    """跑一轮：拿锁、扫描、删除，返回删掉的 thread 数。没拿到锁返回 0 且不扫。"""
    if lock is not None and not await lock.acquire():
        logger.info("checkpoint cleanup skipped: 另一个副本持有锁")
        return 0
    try:
        threads = await scan_stale(retention=retention, limit=limit)
        removed = await purge_threads(threads)
        if threads:
            logger.info("checkpoint cleanup: threads=%d rows=%d", len(threads), removed)
        return len(threads)
    finally:
        if lock is not None:
            await lock.release()

async def checkpoint_cleanup_loop(*, interval: float, lock: RedisLock | None = None) -> None:
    """常驻。先睡再跑；被取消即退出。"""
    while True:
        await asyncio.sleep(interval)
        try:
            await run_once(lock=lock)
        except Exception:  # noqa: BLE001 —— 一次失败不能让循环停下
            logger.exception("checkpoint cleanup failed")
