"""文档上传的落库部分（§3.2，POST /api/v1/documents）：查重 → 存原件 → 建行 → 入队。

顺序不能反：先存原件再建行，先提交再入队。
- 有行没原件：启动对账会把这条行重新入队，worker 取不到原件，文档直接落 failed。
- 没提交就入队：同进程的 worker 可能先于提交取到任务，查不到文档，文档停在 uploading。

force=true 命中已有文档时走重建（§3.4.4）：不新建行、不重存原件，只把状态回到 uploading 再入队。
"""
from __future__ import annotations

import logging
import uuid

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import session_scope
from app.core.db.models import DocStatus, Document, KnowledgeBase
from app.core.rag import df_stats
from app.core.queue import IndexJob, TaskQueue
from app.storage import ObjectStore, object_key
from app.core.services import recycle

class DuplicateDocument(Exception):
    """同一知识库里已有内容相同的文档。"""

    def __init__(self, doc_id: uuid.UUID) -> None:
        super().__init__(str(doc_id))
        self.doc_id = doc_id


async def _find_duplicate(session: AsyncSession, kb_id: uuid.UUID, content_hash: str):
    return (await session.execute(
        select(Document.id).where(Document.kb_id == kb_id, Document.content_hash == content_hash))).first()


async def _remove(tenant_id: str, doc_id: uuid.UUID) -> None:
    async with session_scope(tenant_id) as session:
        await session.execute(delete(Document).where(Document.id == doc_id))


async def upload_document(tenant_id: str, *, kb_id: uuid.UUID, filename: str, mime_type: str,
                          data: bytes, content_hash: str, force: bool,
                          store: ObjectStore, queue: TaskQueue) -> dict:
    """返回 {doc_id, rebuilt}。rebuilt=True 表示 force 命中了已有文档并触发了重建。"""
    async with session_scope(tenant_id) as session:
        dup = await _find_duplicate(session, kb_id, content_hash)
    if dup is not None and not force:
        raise DuplicateDocument(dup.id)

    if dup is not None:
        # force=true：对已有文档重建，不新建行。先让状态回到 uploading 再入队：
        # 入队前进程挂掉，这条行会被启动对账重新入队；旧内容仍在库里可检索，不留中间态。
        async with session_scope(tenant_id) as session:
            await session.execute(
                update(Document).where(Document.id == dup.id)
                .values(status=DocStatus.uploading, error_msg="", failed_items=[]))
        await queue.enqueue(IndexJob(tenant_id=tenant_id, doc_id=str(dup.id)))
        return {"doc_id": str(dup.id), "rebuilt": True}

    doc_id = uuid.uuid4()
    storage_key = object_key(tenant_id, str(doc_id), filename)
    await store.put(storage_key, data)            # 先存原件；存不下去时库里还没有行
    async with session_scope(tenant_id) as session:
        session.add(Document(id=doc_id, kb_id=kb_id, filename=filename, storage_key=storage_key,
                             mime_type=mime_type, size_bytes=len(data), content_hash=content_hash,
                             status=DocStatus.uploading, error_msg="", failed_items=[]))
        await session.flush()                     # 约束错误在这里就冒出来，不留到提交
    try:
        await queue.enqueue(IndexJob(tenant_id=tenant_id, doc_id=str(doc_id)))   # 行已提交
    except Exception:
        # 入不了队就当这次上传没发生。留着行的话，下次启动对账会把它重新入队，
        # 而用户按提示重传时又会撞上查重
        await store.delete(storage_key)
        await _remove(tenant_id, doc_id)
        raise
    return {"doc_id": str(doc_id), "rebuilt": False}

logger = logging.getLogger(__name__)


class DocNotFound(Exception):
    """本租户下没有这篇文档。"""


class DocInFlight(Exception):
    """文档正在入库的中间状态，不能删。"""

    def __init__(self, doc_id: uuid.UUID, status: DocStatus) -> None:
        super().__init__(str(doc_id))
        self.status = status

async def get_document(session, doc_id: uuid.UUID) -> Document | None:
    """按 id 取文档；别的租户的文档在 RLS 下查不到，返回 None。"""
    return (await session.execute(
        select(Document).where(Document.id == doc_id))).scalars().first()

async def list_documents(session, *, kb_id: uuid.UUID | None = None, status: DocStatus | None = None,
                        limit: int = 20, offset: int = 0) -> tuple[list[Document], int]:
    """文档列表（§3.2）。newest first，id 做次序键保证分页稳定。kb_id 和 status 传哪个就按哪个过滤。"""
    def _filtered(stmt):
        if kb_id is not None:
            stmt = stmt.where(Document.kb_id == kb_id)
        if status is not None:
            stmt = stmt.where(Document.status == status)
        return stmt

    total = (await session.execute(
        _filtered(select(func.count()).select_from(Document)))).scalar()
    rows = (await session.execute(
        _filtered(select(Document))
        .order_by(Document.created_at.desc(), Document.id)
        .limit(limit).offset(offset))).scalars().all()
    return list(rows), int(total or 0)

async def delete_document(tenant_id: str, doc_id: uuid.UUID, *, deleted_by: uuid.UUID | None,
                          store) -> dict:
    """删一篇文档（§3.5）：查行加锁 → 拒绝处理中的 → 清向量 → 清原件 → 快照入回收站 → 硬删本行。

    查行和删行在同一个事务里，行锁一直持有到提交：worker 这期间回写不到这篇，不会写进孤儿分块。
    返回 {doc_id, kb_id, filename, failures}。
    """
    async with session_scope(tenant_id) as session:
        doc = (await session.execute(
            select(Document).where(Document.id == doc_id).with_for_update())).scalars().first()
        if doc is None:                               # RLS：别的租户的文档在这里查不到
            raise DocNotFound(doc_id)
        if doc.status in recycle.IN_FLIGHT:
            raise DocInFlight(doc_id, doc.status)
        model_ver = (await session.execute(
            select(KnowledgeBase.embed_model_ver).where(KnowledgeBase.id == doc.kb_id))).scalar()
        failures = await recycle.purge_derived(session, doc, model_ver=model_ver, store=store)
        recycle.add_snapshot(session, source_table="documents", source_pk=str(doc.id),
                             snapshot=recycle.snapshot_row(doc, recycle.DOC_COLUMNS), deleted_by=deleted_by)
        await session.flush()                        # 快照写不进去就到这里为止，行还没删
        await session.execute(
            delete(Document).where(Document.id == doc.id)
            .execution_options(synchronize_session=False))   # 分块随外键级联删除
    await df_stats.mark_stale(tenant_id)  # 分块随外键级联删（§9.4 a′）：事务已提交再标；永不抛
    logger.info("document deleted: tenant=%s doc_id=%s kb_id=%s failures=%d",
                tenant_id, doc_id, doc.kb_id, len(failures))
    return {"doc_id": str(doc_id), "kb_id": str(doc.kb_id), "filename": doc.filename,
            "failures": failures}
