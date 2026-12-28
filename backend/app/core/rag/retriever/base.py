"""检索依赖的鸭子类型协议 + 命中归一。命中结构直接复用 vectorstore.base.SearchHit，不另定义。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from app.core.rag.chunking.base import index_text
from app.core.rag.vectorstore.base import SearchHit

class HitSource(StrEnum):
    """检索路标签：用于归一与降级原因前缀。"""
    VECTOR = "vector"
    FTS = "fts"

def hit_text(hit: SearchHit) -> str:
    """给 reranker 和提示词用的文本：标题路径在前，正文在后。没有标题就是正文本身。"""
    return index_text(hit.metadata.get("header_path") or "", hit.content)

def as_hit(raw: Any) -> SearchHit:
    """把一路的原始返回统一成 SearchHit。已是 SearchHit 直接返回；另支持属性对象、三元组、dict。
    SearchHit 的 doc_id / content 属性读的是 metadata，所以对象上的同名字段要折进 metadata。"""
    if isinstance(raw, SearchHit):
        return raw
    if isinstance(raw, tuple) and len(raw) == 3:
        hit_id, score, meta = raw
    elif isinstance(raw, Mapping):
        hit_id, score, meta = raw.get("id"), raw.get("score", 0.0), raw
    else:
        meta = getattr(raw, "metadata", None) or {}
        hit_id = getattr(raw, "id", None) or getattr(raw, "chunk_id", None)
        score = getattr(raw, "score", 0.0) or 0.0
    if not hit_id:
        raise ValueError(f"检索结果缺 chunk id: {raw!r}")
    meta = dict(meta) if isinstance(meta, Mapping) else {}
    for key in ("doc_id", "content"):                        # 属性/键级的同名字段折进 metadata
        if not meta.get(key):
            val = raw.get(key) if isinstance(raw, Mapping) else getattr(raw, key, None)
            if val is not None:
                meta[key] = val
    return SearchHit(str(hit_id), float(score or 0.0), meta)

@runtime_checkable
class QueryEmbedder(Protocol):
    """与 TextEmbeddingService 对齐（3-③）。"""
    model_ver: str
    @property
    def available(self) -> bool: ...
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

@runtime_checkable
class VectorSearcher(Protocol):
    async def search(self, query_vector: list[float], k: int, kb_ids: Sequence[str]) -> Sequence[Any]: ...

@runtime_checkable
class FtsSearcher(Protocol):
    async def search(self, query: str, k: int, kb_ids: Sequence[str]) -> Sequence[Any]: ...

@runtime_checkable
class RerankerLike(Protocol):
    """与 core.models.base.Reranker 对齐（async）。"""
    async def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]: ...
