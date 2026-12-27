"""知识库的建、列、查（§3.2，/api/v1/kb）。路由负责认证和错误码，这里只管数据。"""

from __future__ import annotations

import logging

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import session_scope
from app.core.db.models import Document, KnowledgeBase
from app.core.models import factory
from app.core.services import recycle


class EmbeddingNotConfigured(RuntimeError):
    """向量模型没有配置。建库要固化模型版本，这时建不了。"""


class KbNameTaken(ValueError):
    """同一租户下名称已存在。"""


def current_embed_model_ver() -> str:
    """建库时把向量模型版本固定下来（红线 10）：以后换模型也不会改动已有知识库的归属。"""
    embedder = factory.get_text_embedder()
    if embedder is None:
        raise EmbeddingNotConfigured("text_embedding")
    return embedder.model_ver


async def create_kb(session: AsyncSession, *, name: str, description: str,
                    embed_model_ver: str) -> KnowledgeBase:
    kb = KnowledgeBase(name=name, description=description, embed_model_ver=embed_model_ver)
    session.add(kb)
    try:
        # 唯一约束要在这里触发：session_scope 是退出时才提交，留到那时才冲突就成了未归类的内部错误
        await session.flush()
    except IntegrityError as e:
        raise KbNameTaken(name) from e
    await session.refresh(kb)        # created_at 是库端默认值，刷新后才有
    return kb


async def list_kbs(session: AsyncSession, *, limit: int, offset: int) -> tuple[list[KnowledgeBase], int]:
    total = (await session.execute(select(func.count()).select_from(KnowledgeBase))).scalar()
    rows = (await session.execute(
        select(KnowledgeBase)
        .order_by(KnowledgeBase.created_at.desc(), KnowledgeBase.id)
        .limit(limit).offset(offset))).scalars().all()
    return list(rows), int(total)


async def get_kb(session: AsyncSession, kb_id) -> KnowledgeBase | None:
    return (await session.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))).scalars().first()

logger = logging.getLogger(__name__)


class KbNotFound(Exception):
    """本租户下没有这个知识库。"""


class KbInFlight(Exception):
    """库里有正在入库的文档，一篇都不能动。"""

    def __init__(self, doc_ids: list[str]) -> None:
        super().__init__(str(doc_ids))
        self.doc_ids = doc_ids


async def delete_kb(tenant_id: str, kb_id: uuid.UUID, *, deleted_by: uuid.UUID | None,
                    store) -> dict:
    """删知识库：库里每篇文档走一遍单篇删除，全部完成后删库行。整个在一个事务里。

    库行从查到删一直持有行锁：上传新文档要引用这一行，会被挡到提交之后。
    返回 {kb_id, name, deleted_docs, failures}。库是空的也能删。
    """
    async with session_scope(tenant_id) as session:
        kb = (await session.execute(
            select(KnowledgeBase).where(KnowledgeBase.id == kb_id).with_for_update())).scalars().first()
        if kb is None:
            raise KbNotFound(kb_id)
        docs = (await session.execute(
            select(Document).where(Document.kb_id == kb_id)
            .with_for_update().order_by(Document.created_at))).scalars().all()
        stuck = [str(d.id) for d in docs if d.status in recycle.IN_FLIGHT]
        if stuck:                                      # 先看全库，有一篇在处理就一篇不动
            raise KbInFlight(stuck)
        deleted, failures = [], []
        for d in docs:
            failures += [dict(f, doc_id=str(d.id))
                         for f in await recycle.purge_derived(session, d, model_ver=kb.embed_model_ver,
                                                              store=store)]
            recycle.add_snapshot(session, source_table="documents", source_pk=str(d.id),
                                 snapshot=recycle.snapshot_row(d, recycle.DOC_COLUMNS), deleted_by=deleted_by)
            await session.flush()
            await session.execute(
                delete(Document).where(Document.id == d.id)
                .execution_options(synchronize_session=False))
            deleted.append(str(d.id))
        recycle.add_snapshot(session, source_table="knowledge_bases", source_pk=str(kb.id),
                             snapshot=recycle.snapshot_row(kb, recycle.KB_COLUMNS), deleted_by=deleted_by)
        await session.flush()
        await session.execute(
            delete(KnowledgeBase).where(KnowledgeBase.id == kb_id)
            .execution_options(synchronize_session=False))
    logger.info("kb deleted: tenant=%s kb_id=%s docs=%d failures=%d", tenant_id, kb_id, len(deleted), len(failures))
    return {"kb_id": str(kb_id), "name": kb.name, "deleted_docs": deleted, "failures": failures}
