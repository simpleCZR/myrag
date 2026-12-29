"""启动对账（§3.4.4，单机档进程启动时先跑一轮）。

进程内队列重启即丢，停机时正在处理的文档会停在 uploading / parsing / indexing；
partial 的文档按方案在启动时自动重放一次。这里把它们找出来重新入队。入库幂等，重跑不产生重复数据。

- 扫描跨租户：应用账号受 RLS 约束会一行都看不到，所以只读扫描走 migration_url
  （不受 RLS 约束的角色）。这是跨租户读的三处之一（另两处是审批超时扫描 approval_timeout、checkpoint 清扫 checkpoint_cleanup），三处的扫描都必须保持只读、单条固定 SELECT；checkpoint 清扫随后用三条固定 DELETE 删 LangGraph 自己的表，
  不接收外部输入，不用于业务请求（红线 24 的例外，仅限系统任务）。
- 不传 older_than 时全部重新入队：仅当本进程是唯一消费者时成立，即进程内队列的单机档。
  多副本或独立 worker 进程时必须传 older_than，跳过正在处理的文档。
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db.models import DocStatus, Document
from app.core.queue import IndexJob, QueueFull

logger = logging.getLogger(__name__)

# 停在中间状态的三种，加上启动时自动重放一次的 partial
REPLAYABLE = (DocStatus.uploading, DocStatus.parsing, DocStatus.indexing, DocStatus.partial)

EnqueueFn = Callable[[IndexJob], Awaitable[None]]


@dataclass
class ReconcileReport:
    found: list[IndexJob] = field(default_factory=list)   # 扫描到的全部
    enqueued: int = 0
    deferred: int = 0                                     # 队列满，没放进去的
    dry_run: bool = False


async def scan_replayable(*, older_than: timedelta | None = None,
                          states: tuple = REPLAYABLE) -> list[IndexJob]:
    """跨租户只读扫描。older_than：只取 updated_at 早于 now - older_than 的。states 默认是全部可重放状态。"""
    url = get_settings().database.migration_url
    if not url:
        raise RuntimeError("启动对账需要 database.migration_url：跨租户扫描要用不受 RLS 约束的角色")
    stmt = select(Document.id, Document.tenant_id).where(Document.status.in_(states))
    if older_than is not None:
        stmt = stmt.where(Document.updated_at < func.now() - older_than)
    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:
            rows = (await conn.execute(stmt.order_by(Document.created_at))).all()
    finally:
        await engine.dispose()
    return [IndexJob(tenant_id=r.tenant_id, doc_id=str(r.id)) for r in rows]


async def requeue_stuck(*, enqueue: EnqueueFn, older_than: timedelta | None = None,
                       dry_run: bool = False, states: tuple = REPLAYABLE) -> ReconcileReport:
    """把卡住的文档重新入队。队列满时停下并报告剩余数量，下一次对账再补。"""
    jobs = await scan_replayable(older_than=older_than, states=states)
    report = ReconcileReport(found=jobs, dry_run=dry_run)
    if dry_run:
        return report
    for job in jobs:
        try:
            await enqueue(job)
        except QueueFull:
            report.deferred = len(jobs) - report.enqueued
            break
        report.enqueued += 1
        logger.info("reconcile requeued: tenant=%s doc_id=%s", job.tenant_id, job.doc_id)
    logger.info("reconcile done: found=%d enqueued=%d deferred=%d",
                len(jobs), report.enqueued, report.deferred)
    return report
