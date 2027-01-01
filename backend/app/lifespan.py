"""进程生命周期：启动时装配依赖、跑一轮启动对账、拉起 worker；关闭时按相反顺序收尾。

- 启动对账只在进程内队列下运行：只有此时本进程才是唯一消费者，可以把全部卡住的文档重新入队。
  Redis 队列多副本时要跳过，否则会把别的副本正在处理的文档再排一遍。
- 向量库是可选依赖：装不上或连不上就只写全文检索，记告警，不拒绝启动。
"""
from __future__ import annotations

import asyncio
import inspect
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
from datetime import timedelta
from app.core.queue.reconcile_loop import reconcile_loop
from app.core.services.approval_timeout import approval_timeout_loop
from app.core.services.checkpoint_cleanup import checkpoint_cleanup_loop
from app.core.queue.redis import RedisLock
from app.core.logging_setup import configure_logging
from app.core.mcp.manager import McpManager
from app.core.db import current_tenant  # 模块路径取自 builtin.py

logger = logging.getLogger(__name__)

SHUTDOWN_TIMEOUT = 30          # 关闭时等 worker 处理完已入队任务的秒数


def _reconcile_lock(settings) -> RedisLock | None:
    """redis 后端多副本，用锁保证同一时刻只有一个副本对账；local 是单进程，不需要。"""
    if settings.queue.backend != "redis":
        return None
    from redis import asyncio as aioredis
    client = aioredis.from_url(settings.redis.url)
    return RedisLock(client, "rag:lock:reconcile", settings.queue.reconcile_lock_ttl_seconds * 1000)


def _approval_lock(settings) -> RedisLock | None:
    """审批超时扫描的副本锁，同 _reconcile_lock：只有 redis 后端多副本才需要。"""
    if settings.queue.backend != "redis":
        return None
    from redis import asyncio as aioredis
    client = aioredis.from_url(settings.redis.url)
    return RedisLock(client, "rag:lock:approval", settings.queue.reconcile_lock_ttl_seconds * 1000)

def _checkpoint_lock(settings) -> RedisLock | None:
    """checkpoint 保留期清扫的副本锁，同 _reconcile_lock：只有 redis 后端多副本才需要。"""
    if settings.queue.backend != "redis":
        return None
    from redis import asyncio as aioredis
    client = aioredis.from_url(settings.redis.url)
    return RedisLock(client, "rag:lock:checkpoint", settings.queue.reconcile_lock_ttl_seconds * 1000)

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


def _mcp_transport_factory(cfg):
    from app.core.mcp.transport import build_transport  # MB-4 提供；延迟导入避免模块级耦合

    return build_transport(cfg)


def _tenant_id_provider():
    # 未登录等无租户上下文时可能抛错或返回 None：manager 把异常当作“不带租户”
    return getattr(current_tenant(), "id", None)


_prewarm_task_ref: dict = {} # 预热任务引用


async def _prewarm_reranker() -> None:
    """启动后后台预热 reranker：冷启动实测 23-32 s，比工具默认超时还长；失败不阻断启动。"""
    import inspect

    try:
        reranker = factory.get_reranker()
        if reranker is None:
            logger.info("reranker 未配置，跳过预热")
            return
        res = reranker.rerank("预热", ["预热"])
        if inspect.isawaitable(res):
            await res
        logger.info("reranker 预热完成")
    except asyncio.CancelledError:
        raise
    except Exception as e: # 预热失败只影响首个检索的速度
        logger.warning("reranker 预热失败（首个检索会慢）: %s: %s", type(e).__name__, e)


@asynccontextmanager
async def lifespan(app):
    if app is None:  # direct-enter from tests/scripts without a FastAPI: keep app.state usable
        import types
        app = types.SimpleNamespace(state=types.SimpleNamespace())
    configure_logging(level=get_settings().logging.level, fmt=get_settings().logging.fmt)
    init_engine()
    queue = get_queue()
    logger.info("capabilities: %s", factory.capability_report())
    worker_task = None
    reconcile_task = None
    approval_task = None
    checkpoint_task = None
    try:
        await _startup_reconcile(queue)
        indexer = build_indexer()
        # worker 要的是可调用对象 (doc_id, tenant_id)；indexer.index 这个绑定方法正好是这个形状
        worker_task = asyncio.create_task(IndexWorker(queue, indexer.index).run())
        settings = get_settings()
        reconcile_task = asyncio.create_task(reconcile_loop(
            queue,
            interval=settings.queue.reconcile_interval_seconds,
            older_than=timedelta(minutes=settings.queue.reconcile_stuck_minutes),
            lock=_reconcile_lock(settings)))
        approval_task = asyncio.create_task(approval_timeout_loop(
            interval=settings.agent.hitl.scan_interval_seconds, lock=_approval_lock(settings)))
        checkpoint_task = asyncio.create_task(checkpoint_cleanup_loop(
            interval=settings.agent.checkpoint_cleanup_interval_seconds, lock=_checkpoint_lock(settings)))
        # MCP（§3.5.8）：servers 为空时零行为；单服务握手失败只降级（warning），不拒绝启动
        mcp_manager = McpManager(settings.mcp, _mcp_transport_factory, tenant_provider=_tenant_id_provider)
        app.state.mcp_manager = mcp_manager  # 管理接口/健康检查读 snapshot()
        await mcp_manager.start()
        _prewarm_task_ref["task"] = asyncio.create_task(_prewarm_reranker())
        yield

    finally:
        ptask = _prewarm_task_ref.get("task")
        if ptask is not None and not ptask.done():
            ptask.cancel()
        if reconcile_task is not None:
            reconcile_task.cancel()       # 先停对账，再去关队列：关了的队列不能再入队
        if approval_task is not None:
            approval_task.cancel()         # 正在恢复的轮次按 run_turn 的 finally 记 cancelled
        if checkpoint_task is not None:
            checkpoint_task.cancel()       # 只删三张系统表且在事务里，中断不留半截
        # 等被取消的常驻任务真正停下（finally 里的锁释放、流收尾），再去关队列/引擎
        _stopped = [t for t in (ptask, reconcile_task, approval_task, checkpoint_task) if t is not None]
        if _stopped:
            await asyncio.gather(*_stopped, return_exceptions=True)

        await queue.close()              # 不再接新任务；已入队的仍要处理完
        if worker_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=SHUTDOWN_TIMEOUT)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                worker_task.cancel()     # 超时：正在处理的文档停在中间状态，下次启动对账补
        reset_queue()
        mcp_manager = getattr(app.state, "mcp_manager", None)  # 启动期更早抛异常时可能没挂上
        if mcp_manager is not None:
            await mcp_manager.close()  # 注销 MCP 工具；幂等；每会话最多等 CLOSE_TIMEOUT
        await dispose_engine()
        from app.core.rag.tables.query import dispose_business_engines    # 延迟 import：query 模块带 sqlglot，不在启动时加载
        result = dispose_business_engines()      # 业务库小池：主库关了再关；没建过则零行为
        if inspect.isawaitable(result):
            await result
