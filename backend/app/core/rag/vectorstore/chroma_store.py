"""Chroma 实现：embedded / server 两模式由 settings.chroma 决定。

- chromadb 延迟导入，单测用 duck-typed collection（FakeCollection）即可，不依赖真实实例
- 同步的 chroma 调用全部经 asyncio.to_thread，不阻塞事件循环
- metadata 编解码：text_offset (s, e) ↔ text_offset_start / text_offset_end；parent_seq None ↔ -1
- score = 1 - cosine distance（越大越相似），与 RRF / reranker 的约定一致
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path

from app.core.rag.vectorstore.base import SearchHit, VectorItem
from app.core.rag.vectorstore.tenant import collection_name, kb_filter

BATCH = 1000          # 低于 Chroma 单次 upsert 上限，避免大批量撞限制
_NONE_INT = -1        # parent_seq 为空（父块本身）时的占位


def _encode_metadata(meta: Mapping[str, object]) -> dict:
    """dict → Chroma 可接受的扁平 metadata（只允许 str/int/float/bool）。"""
    out: dict = {}
    for k, v in meta.items():
        if k == "text_offset":
            s, e = v  # type: ignore[misc]
            out["text_offset_start"], out["text_offset_end"] = int(s), int(e)
        elif k == "parent_seq":
            out[k] = _NONE_INT if v is None else int(v)  # type: ignore[arg-type]
        elif v is None:
            continue
        elif isinstance(v, (bool, int, float, str)):
            out[k] = v
        else:
            raise ValueError(f"不支持的 metadata 类型: {k}={v!r}（Chroma 不支持 list/嵌套 dict）")
    return out


def _decode_metadata(meta: Mapping[str, object]) -> dict:
    out = dict(meta)
    if "text_offset_start" in out:
        out["text_offset"] = (out.pop("text_offset_start"), out.pop("text_offset_end"))
    if out.get("parent_seq") == _NONE_INT:
        out["parent_seq"] = None
    return out


class ChromaVectorStore:
    def __init__(self, collection, model_ver: str, *, kind: str = "text") -> None:
        self._collection = collection           # duck-typed: count/upsert/delete/query
        self.model_ver = model_ver
        self.collection_name = collection_name(model_ver, kind)

    @classmethod
    def from_settings(cls, chroma_cfg, model_ver: str) -> "ChromaVectorStore":
        """按 settings.chroma 装配。先校验模式再导入 chromadb，配置错误时不需要 chromadb 已安装。"""
        mode = getattr(chroma_cfg, "mode", "embedded")
        if mode not in ("embedded", "server"):
            raise ValueError(f"未知 chroma.mode: {mode}")
        name = collection_name(model_ver)

        import chromadb                     # 延迟导入：重依赖，只在真正连库时需要
        if mode == "embedded":
            path = Path(chroma_cfg.persist_dir).expanduser().resolve()
            path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(path))
        else:
            client = chromadb.HttpClient(url=chroma_cfg.server_url)
        collection = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        return cls(collection, model_ver)

    # ── 校验 ──
    def _check(self, item: VectorItem, dim: int | None) -> int:
        ver = item.metadata.get("emb_ver", self.model_ver)
        if ver != self.model_ver:
            raise ValueError(f"chunk {item.id} 的 embedding 版本 {ver!r} 与 collection {self.model_ver!r} 不一致")
        if not item.embedding:
            raise ValueError(f"chunk {item.id} 缺向量")
        if dim is not None and len(item.embedding) != dim:
            raise ValueError(f"chunk {item.id} 向量维度 {len(item.embedding)} 与本批 {dim} 不一致")
        return len(item.embedding)

    # ── 写 ──
    async def upsert_many(self, items: Sequence[VectorItem]) -> int:
        items = list(items)
        if not items:
            return 0
        ids, embs, metas, dim = [], [], [], None
        for it in items:
            dim = self._check(it, dim)
            ids.append(it.id)
            embs.append([float(x) for x in it.embedding])
            metas.append(_encode_metadata(dict(it.metadata)))
        written = 0
        for i in range(0, len(ids), BATCH):
            sl = slice(i, i + BATCH)
            await asyncio.to_thread(self._upsert_batch, ids[sl], embs[sl], metas[sl])
            written += len(ids[sl])
        return written

    def _upsert_batch(self, ids, embs, metas) -> None:
        self._collection.upsert(ids=ids, embeddings=embs, metadatas=metas)

    async def delete_many(self, ids: Sequence[str]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        await asyncio.to_thread(self._collection.delete, ids=ids)
        return len(ids)

    # ── 读 ──
    async def search(self, embedding: Sequence[float], k: int, kb_ids: Sequence[str]) -> list[SearchHit]:
        results = await self.search_many([embedding], k, kb_ids)
        return results[0]

    async def search_many(self, embeddings: Sequence[Sequence[float]], k: int,
                          kb_ids: Sequence[str]) -> list[list[SearchHit]]:
        where = kb_filter(kb_ids)                 # 永远带租户过滤
        n = max(1, min(k, await asyncio.to_thread(self._collection.count)))
        res = await asyncio.to_thread(
            self._collection.query,
            query_embeddings=[[float(x) for x in e] for e in embeddings],
            n_results=n, where=where,
        )
        out: list[list[SearchHit]] = []
        for ids, metas, dists in zip(res["ids"], res["metadatas"], res["distances"]):
            out.append([SearchHit(id=i, score=1.0 - float(d), metadata=_decode_metadata(m))
                        for i, m, d in zip(ids, metas, dists)])
        return out
