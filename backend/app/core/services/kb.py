"""知识库的建、列、查（§3.2，/api/v1/kb）。路由负责认证和错误码，这里只管数据。"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db.models import KnowledgeBase
from app.core.models import factory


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
