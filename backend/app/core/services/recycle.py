"""回收站（§3.5）：删除的唯一通道。快照只留行的副本，不提供恢复。

- 快照和删行在调用方的事务里一起提交，要么都有、要么都没有。
- 清派生数据的顺序（§3.4.4，先派生后源）：向量库文本 → 对象存储原件；
  分块和文档行由调用方在同一事务里删。视觉向量、图片记录、表格还没建，建表时补在这条链上。
- 某一步失败不中断：记进 failures 继续下一步，由接口如实返回。孤儿数据的扫描还没做。
- 到期清除：保留 settings.recycle_days 天。跨租户那一步只读（只取租户名），
  删除逐个租户回到受行级安全约束的会话里做。
"""
from __future__ import annotations

import enum
import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.core.config.settings import get_settings
from app.core.db import session_scope
from app.core.db.models import Chunk, DocStatus, Document, Recycle
from app.core.db.models import Trace

logger = logging.getLogger(__name__)

# worker 还会往这几个状态的文档写分块，删行会留下孤儿，一律拒绝
IN_FLIGHT = (DocStatus.uploading, DocStatus.parsing, DocStatus.indexing)
DOC_COLUMNS = ("id", "kb_id", "filename", "storage_key", "mime_type", "size_bytes",
               "content_hash", "status", "error_msg", "failed_items", "created_at", "updated_at")
KB_COLUMNS = ("id", "name", "description", "embed_model_ver", "created_at")

def get_text_vector_store(model_ver: str):
    """文档的向量写在建库时固化的模型版本对应的 collection 里。向量库装不上或连不上返回 None。"""
    try:
        from app.core.rag.vectorstore.chroma_store import ChromaVectorStore   # 延迟导入：可选依赖
        return ChromaVectorStore.from_settings(get_settings().chroma, model_ver)
    except Exception as e:  # noqa: BLE001 —— 可选依赖，缺失即降级
        logger.warning("向量库不可用（%s: %s）：删除时不清理向量", type(e).__name__, e)
        return None


def snapshot_row(obj, columns: tuple[str, ...]) -> dict:
    """行的副本：只收调用方点名的列，时间、枚举、uuid 转成能进 JSONB 的值。"""
    out: dict = {}
    for name in columns:
        v = getattr(obj, name)
        if isinstance(v, datetime):
            v = v.isoformat()
        elif isinstance(v, enum.Enum):
            v = v.value
        elif isinstance(v, uuid.UUID):
            v = str(v)
        out[name] = v
    return out


def add_snapshot(session: AsyncSession, *, source_table: str, source_pk: str,
                 snapshot: dict, deleted_by: uuid.UUID | None) -> None:
    """tenant_id 由租户上下文在 flush 时盖章，这里不手填。"""
    session.add(Recycle(source_table=source_table, source_pk=source_pk,
                        row_snapshot=snapshot, deleted_by=deleted_by))


async def purge_derived(session: AsyncSession, doc: Document, *, model_ver: str, store) -> list[dict]:
    """清掉一篇文档的派生数据，返回没清掉的步骤 [{step, error}]。分块和文档行由调用方删。"""
    failures: list[dict] = []
    ids = [str(i) for i in (await session.execute(
        select(Chunk.id).where(Chunk.doc_id == doc.id))).scalars().all()]
    if ids:
        vector_store = get_text_vector_store(model_ver)
        if vector_store is None:
            failures.append({"step": "vector_text", "error": "向量库不可用，未清理"})
        else:
            try:
                await vector_store.delete_many(ids)
            except Exception as e:  # noqa: BLE001 —— 记下来继续，不挡住后面的步骤
                failures.append({"step": "vector_text", "error": f"{type(e).__name__}: {e}"})
    try:
        await store.delete(doc.storage_key)          # 不存在视为成功，重试是幂等的
    except Exception as e:  # noqa: BLE001
        failures.append({"step": "object", "error": f"{type(e).__name__}: {e}"})
    return failures


async def purge_expired(*, now: datetime | None = None) -> int:
    """删掉超过保留期的快照，返回删了几行。没有 migration_url 时抛 RuntimeError。"""
    url = get_settings().database.migration_url
    if not url:
        raise RuntimeError("回收站清除需要 database.migration_url：跨租户扫描要用不受 RLS 约束的角色")
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=get_settings().recycle_days)
    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:        # 跨租户只读：只取租户名
            tenants = (await conn.execute(
                select(Recycle.tenant_id).where(Recycle.deleted_at < cutoff).distinct())).scalars().all()
    finally:
        await engine.dispose()
    removed = 0
    for tenant_id in tenants:
        async with session_scope(tenant_id) as session:
            removed += (await session.execute(
                delete(Recycle).where(Recycle.deleted_at < cutoff)
                .execution_options(synchronize_session=False))).rowcount
    if removed:
        logger.info("recycle purged: rows=%d", removed)
    return removed



async def purge_traces(*, now: datetime | None = None) -> int:
    """删掉超过 settings.trace_retention_days 的 trace 行，返回删了几行。没有 migration_url 时抛 RuntimeError。
    固定 DELETE、只碰 traces 表：红线 24 第四个跨租户例外——语句里不带任何来自请求的值，日期上限由配置给。"""
    url = get_settings().database.migration_url
    if not url:
        raise RuntimeError("trace 清理需要 database.migration_url：跨租户删除要用不受 RLS 约束的角色")
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=get_settings().trace_retention_days)
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            removed = (await conn.execute(
                delete(Trace).where(Trace.created_at < cutoff)
                .execution_options(synchronize_session=False))).rowcount
    finally:
        await engine.dispose()
    if removed:
        logger.info("traces purged: rows=%d", removed)
    return removed
