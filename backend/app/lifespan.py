"""进程生命周期：启动时装配依赖、跑一轮启动对账、拉起 worker；关闭时按相反顺序收尾。

- 启动对账只在进程内队列下运行：只有此时本进程才是唯一消费者，可以把全部卡住的文档重新入队。
  Redis 队列多副本时要跳过，否则会把别的副本正在处理的文档再排一遍。
- 向量库是可选依赖：装不上或连不上就只写全文检索，记告警，不拒绝启动。
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from app.core.config.settings import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.models import factory
from app.core.queue import get_queue, reset_queue
from app.core.queue.worker import IndexWorker
from app.core.rag.embedders.service import TextEmbeddingService
from app.core.rag.indexer import DocumentIndexer
from app.core.services.reconcile import requeue_stuck
from app.storage import get_object_store

logger = logging.getLogger(__name__)

SHUTDOWN_TIMEOUT = 30          # 关闭时等 worker 处理完已入队任务的秒数


def build_indexer() -> DocumentIndexer:
    embedder = TextEmbeddingService.from_components()
    vector_store = None
    if embedder.available:
        try:
            from app.core.rag.vectorstore.chroma_store import ChromaVectorStore
            vector_store = ChromaVectorStore.from_settings(get_settings().chroma, embedder.model_ver)
        except Exception as e:  # noqa: BLE001 —— 可选依赖，缺失即降级
            logger.warning("向量库不可用（%s: %s）：本次只写全文检索", type(e).__name__, e)
    loader = factory.get_loader()
    if loader is None:
        logger.error("解析器未配置（models.yaml 的 parser）：所有文档都会入库失败")
    return DocumentIndexer(loader=loader, embedder=embedder,
                          object_store=get_object_store(), vector_store=vector_store)


async def _startup_reconcile(queue) -> None:
    if get_settings().queue.backend != "local":
        logger.info("startup reconcile skipped: 非 local 队列由定时对账负责")
        return
    try:
        report = await requeue_stuck(enqueue=queue.enqueue)
    except RuntimeError as e:            # 没配 migration_url：大声记下来，但不因此拒绝启动
        logger.error("startup reconcile failed: %s", e)
        return
    logger.info("startup reconcile: found=%d enqueued=%d deferred=%d",
                len(report.found), report.enqueued, report.deferred)


@asynccontextmanager
async def lifespan(app):
    init_engine()
    queue = get_queue()
    logger.info("capabilities: %s", factory.capability_report())
    worker_task = None
    try:
        await _startup_reconcile(queue)
        indexer = build_indexer()
        # worker 要的是可调用对象 (doc_id, tenant_id)；indexer.index 这个绑定方法正好是这个形状
        worker_task = asyncio.create_task(IndexWorker(queue, indexer.index).run())
        yield

    finally:
        await queue.close()              # 不再接新任务；已入队的仍要处理完
        if worker_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=SHUTDOWN_TIMEOUT)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                worker_task.cancel()     # 超时：正在处理的文档停在中间状态，下次启动对账补
        reset_queue()
        await dispose_engine()
