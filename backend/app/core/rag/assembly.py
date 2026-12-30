"""检索器装配（原 services/chat.py 的 build_retriever，决策 A 后随 knowledge_search 工具搬到 rag 层）。
按当前配置装 HybridRetriever；装不上返回 None，由调用方按检索不可用处理，不在这里抛。
builtin.knowledge_search 对本模块做延迟 import：避免启动时装模型，也避免循环。"""
from __future__ import annotations

import logging

from app.core.config.settings import get_settings
from app.core.db import session_scope
from app.core.models import factory
from app.core.rag.embedders.service import TextEmbeddingService
from app.core.rag.gpu_manager import get_gpu_manager
from app.core.rag.retriever import HybridRetriever
from app.core.rag.retriever.fts_idf import build_fts

logger = logging.getLogger(__name__)


class _NoVector:
    """向量库装不上时的占位：调用即失败，由 HybridRetriever 记成 vector_failed 并走关键词路。"""

    async def search(self, query_vector, k, kb_ids):
        raise RuntimeError("vector store unavailable")


def build_retriever(tenant_id: str) -> HybridRetriever | None:
    """按当前配置装检索器。装不上返回 None，由调用方按检索不可用处理，不在这里抛。"""
    try:
        embedder = TextEmbeddingService.from_components()
        vector = _NoVector()
        if embedder.available:
            try:
                from app.core.rag.vectorstore.chroma_store import ChromaVectorStore   # 可选依赖
                vector = ChromaVectorStore.from_settings(get_settings().chroma, embedder.model_ver)
            except Exception as e:  # noqa: BLE001 —— 装不上只走关键词路，运行时记降级
                logger.warning("向量库不可用（%s: %s）：检索只走关键词路", type(e).__name__, e)
        # PGFtsSearch / IdfFtsSearch 默认读当前租户上下文，而 session_scope 退出时会把它清掉，所以显式给作用域
        return HybridRetriever(embedder, vector, build_fts(tenant_id, lambda: session_scope(tenant_id)),
                               reranker=factory.get_reranker(), gpu=get_gpu_manager())
    except Exception as e:  # noqa: BLE001 —— 配置问题按检索不可用处理
        logger.error("检索器装配失败（%s: %s）", type(e).__name__, e)
        return None
