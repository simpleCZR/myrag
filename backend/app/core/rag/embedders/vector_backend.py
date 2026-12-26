"""把 VectorStore 包成 consistency.SyncBackend。先全部校验、再落库（校验失败时一条都不写）。"""
from __future__ import annotations

from collections.abc import Sequence

from app.core.rag.consistency import ChunkWrite, SyncBackend
from app.core.rag.vectorstore.base import VectorItem, VectorStore


class VectorSyncBackend:
    def __init__(self, store: VectorStore, model_ver: str) -> None:
        self._store = store
        self._model_ver = model_ver

    def _item(self, w: ChunkWrite) -> VectorItem:
        kb_id = w.metadata.get("kb_id")
        if not kb_id:
            raise ValueError(f"chunk {w.id} 缺 kb_id（租户过滤依赖它，禁止无 kb 写入）")
        if not w.embedding:
            raise ValueError(f"chunk {w.id} 缺向量")
        meta = dict(w.metadata)
        meta.update(chunk_id=str(w.id), doc_id=str(w.doc_id), content=w.content, emb_ver=self._model_ver)
        return VectorItem(id=str(w.id), embedding=w.embedding, metadata=meta)

    async def apply(self, upserts: Sequence[ChunkWrite], deletes: Sequence[str]) -> int:
        items = [self._item(w) for w in upserts]       # 先校验整批
        n = await self._store.delete_many(list(deletes))
        return n + await self._store.upsert_many(items)
