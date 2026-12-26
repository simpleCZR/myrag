"""向量库抽象（§3.3）。实现只认 VectorItem / SearchHit，不暴露任何厂商类型。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class VectorItem:
    id: str                                   # chunk 确定性 id 的字符串形式（chroma 只接受 str），幂等锚点
    embedding: Sequence[float]
    metadata: Mapping[str, object]            # 必含 doc_id / kb_id / content；emb_ver 缺省取 collection 的 model_ver


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float                              # 相似度，越大越好（实现负责把距离换算过来）
    metadata: dict = field(default_factory=dict)

    @property
    def content(self) -> str:
        return self.metadata.get("content", "")

    @property
    def doc_id(self) -> str | None:
        return self.metadata.get("doc_id")


@runtime_checkable
class VectorStore(Protocol):
    collection_name: str

    async def upsert_many(self, items: Sequence[VectorItem]) -> int: ...
    async def delete_many(self, ids: Sequence[str]) -> int: ...
    async def search(self, embedding: Sequence[float], k: int, kb_ids: Sequence[str]) -> list[SearchHit]: ...
    async def search_many(self, embeddings: Sequence[Sequence[float]], k: int,
                          kb_ids: Sequence[str]) -> list[list[SearchHit]]: ...
