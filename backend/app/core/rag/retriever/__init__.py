"""M03-④ 检索核心：命中归一、RRF 融合、rerank、混合编排，以及 PG FTS 读路径。"""
from app.core.config.settings import RetrievalConfig
from app.core.rag.retriever.hybrid import HybridRetriever, RetrievalResult, RetrievalUnavailable
from app.core.rag.retriever.rerank import RerankError, apply_rerank
from app.core.rag.retriever.base import HitSource, as_hit
from app.core.rag.retriever.fusion import rrf_fuse, rrf_scores
from app.core.rag.retriever.fts import PGFtsSearch, request_scope
from app.core.rag.retriever.fts_idf import IdfFtsSearch, build_fts
from app.core.rag.vectorstore.base import SearchHit

__all__ = ["HybridRetriever", "RetrievalConfig", "RetrievalResult", "RetrievalUnavailable",
           "RerankError", "apply_rerank", "HitSource", "as_hit", "rrf_fuse", "rrf_scores",
           "PGFtsSearch", "request_scope", "SearchHit",
           "IdfFtsSearch", "build_fts"]
