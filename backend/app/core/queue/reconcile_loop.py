"""定时对账（§3.4.4）：每隔一段时间把卡住的文档重新入队。

- 只收停在 uploading / parsing / indexing、且超过窗口没更新的文档。不含 partial：
  partial 是常态（个别子项永久失败），定时重放会让它每轮都整篇重跑。
- redis 后端下用 Redis 锁保证同一时刻只有一个副本在跑；进程内队列是单进程，不需要锁。
- 队列已关闭（进程正在退出）就停下；其它错误记日志后等下一轮，不让循环退出。
"""
from __future__ import annotations

import asyncio
import logging
from datetime import timedelta

from app.core.db.models import DocStatus
from app.core.queue.base import QueueClosed
from app.core.queue.redis import RedisLock
from app.core.services.reconcile import ReconcileReport, requeue_stuck
from app.core.services.recycle import purge_expired, purge_traces

logger = logging.getLogger(__name__)

STUCK_STATES = (DocStatus.uploading, DocStatus.parsing, DocStatus.indexing)


async def run_once(queue, *, older_than: timedelta, lock: RedisLock | None = None) -> ReconcileReport | None:
    """跑一轮：先重排卡住的文档，再清过期的回收站快照和到期的 trace。没拿到锁返回 None。"""
    if lock is not None and not await lock.acquire():
        logger.info("periodic reconcile skipped: 另一个副本持有对账锁")
        return None
    try:
        report = await requeue_stuck(enqueue=queue.enqueue, older_than=older_than, states=STUCK_STATES)
        await _purge_recycle()
        await _purge_traces()
        return report
    finally:
        if lock is not None:
            await lock.release()


async def _purge_recycle() -> None:
    """回收站到期清除。失败只记日志，不影响本轮对账的结果，下一轮再清。"""
    try:
        await purge_expired()
    except RuntimeError as e:            # 没配 migration_url，或引擎还没初始化
        logger.warning("recycle purge skipped: %s", e)
    except Exception:  # noqa: BLE001
        logger.exception("recycle purge failed")



async def _purge_traces() -> None:
    """trace 到期清除（红线 24 第四个跨租户例外：固定 DELETE、只碰 traces）。失败只记日志，不影响本轮对账的结果，下一轮再清。"""
    try:
        await purge_traces()
    except RuntimeError as e:  # 没配 migration_url
        logger.warning("trace purge skipped: %s", e)
    except Exception:  # noqa: BLE001
        logger.exception("trace purge failed")


async def reconcile_loop(queue, *, interval: float, older_than: timedelta,
                        lock: RedisLock | None = None) -> None:
    """常驻。先睡再跑：启动对账刚跑过。被取消即退出。"""
    while True:
        await asyncio.sleep(interval)
        try:
            await run_once(queue, older_than=older_than, lock=lock)
        except QueueClosed:
            return
        except Exception:  # noqa: BLE001 —— 一次失败不能让循环停下
            logger.exception("periodic reconcile failed")
