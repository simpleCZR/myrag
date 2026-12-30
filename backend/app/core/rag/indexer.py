"""文档入库编排（§3.1、§3.4.4）：取原件 → 解析 → 切分 → 向量化 → 两步写入 → 回写状态。

- 本模块只编排：解析交给 Loader，切分交给 TextChunker，向量交给 TextEmbeddingService，
  落库交给 sync_chunks 和两个写后端。
- 向量化的文本带标题路径（index_text），chunks.content 不带：检索时靠标题命中，展示时看干净正文。
- 重写已有文档：先取旧子块 id 交给 deletes，再写新子块。同位置换了内容会得到新 id，
  不先删会撞 (doc_id, kind, seq) 唯一约束。旧 id 里与本次写入相同的要排除掉，
  否则 normalize_plan 会把这些子块删了却不再写回。
- 状态只在两个进度节点（parsing / indexing）和结尾写一次；中途任何异常都落 failed，
  error_msg 写明原因。部分失败的 chunk 写进 failed_items，供子项级重放。
- 知识库建库时固化了 embed_model_ver（红线 10），与当前 embedding 不一致直接拒绝。
"""
from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from sqlalchemy import select, update

from app.core.db import session_scope
from app.core.db.models import DocStatus, Document, KnowledgeBase
from app.core.rag import df_stats
from app.core.rag.chunking import ChunkConfig, TextChunker
from app.core.rag.chunking.base import format_header, index_text
from app.core.rag.consistency import RETRYABLE, SyncReport, SyncStep, sync_chunks
from app.core.rag.embedders.service import TextEmbeddingService
from app.core.rag.embedders.vector_backend import VectorSyncBackend
from app.core.rag.embedders.writes import build_chunk_writes
from app.core.rag.pg_sync_backend import PgChunkSyncBackend
from app.core.rag.vectorstore.base import VectorStore
from app.core.rag.loaders.base import Loader

class IndexingError(Exception):
    """入库前置条件不满足，文档落 failed。"""

class EmptyDocument(IndexingError):
    pass

class ModelVersionMismatch(IndexingError):
    pass

@dataclass
class IndexResult:
    doc_id: str
    status: DocStatus
    error_msg: str = ""
    parents: int = 0
    children: int = 0
    failed_items: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status is DocStatus.indexed

def failed_items_from(report: SyncReport) -> list[dict]:
    """没到终态的 chunk × 步骤 → documents.failed_items 条目。"""
    items = []
    for cid, per in report.outcomes.items():
        for step, outcome in per.items():
            if outcome in RETRYABLE:
                items.append({"type": "chunk", "id": cid, "step": step.value,
                              "reason": report.errors.get(step, outcome.value), "retry_count": 0})
    return items

def _error_text(report: SyncReport) -> str:
    parts = [f"{step.value}: {msg}" for step, msg in report.errors.items()]
    for step, outcome in report.delete_outcomes.items():
        if outcome in RETRYABLE:
            parts.append(f"{step.value}: 旧子块删除未完成")
    return "；".join(parts)

async def set_status(tenant_id: str, doc_id: str, status: DocStatus, error_msg: str = "",
                     failed_items: list | None = None) -> None:
    async with session_scope(tenant_id) as session:
        await session.execute(
            update(Document).where(Document.id == uuid.UUID(doc_id))
            .values(status=status, error_msg=error_msg,
                    failed_items=failed_items if failed_items is not None else []))

class DocumentIndexer:
    def __init__(self, *, loader: Loader, embedder: TextEmbeddingService, object_store,
                 vector_store: VectorStore | None, chunk_config: ChunkConfig | None = None,
                 max_attempts: int = 3,
                 sleep: Callable[[float], Awaitable[None]] | None = None) -> None:
        self._loader = loader
        self._embedder = embedder
        self._store = object_store
        self._vector_store = vector_store
        self._cfg = chunk_config or ChunkConfig()
        self._max_attempts = max_attempts
        self._sleep = sleep

    async def index(self, doc_id: str, tenant_id: str) -> IndexResult:
        res = IndexResult(doc_id=doc_id, status=DocStatus.failed)
        try:
            kb_id, filename, storage_key, kb_ver = await self._meta(doc_id, tenant_id)
            if kb_ver != self._embedder.model_ver:
                raise ModelVersionMismatch(
                    f"知识库固化 embed_model_ver={kb_ver!r}，当前 embedding="
                    f"{self._embedder.model_ver!r}（红线 10：换模型须全量重建）")

            await set_status(tenant_id, doc_id, DocStatus.parsing)
            blocks = await self._loader.parse(await self._store.get(storage_key), filename)
            if not any((b.get("text") or "").strip() for b in blocks):
                raise EmptyDocument("解析后无内容：loader 没有产出任何文本 block")

            await set_status(tenant_id, doc_id, DocStatus.indexing)

            chunker = TextChunker(self._cfg)
            parents, children = chunker.split(blocks)
            chunker.build_ids(doc_id, parents + children)
            res.parents, res.children = len(parents), len(children)

            pg = PgChunkSyncBackend(tenant_id)
            await pg.replace_parents(doc_id, parents)              # 父块只落 PG
            vectors = await self._embedder.embed(                    # 向量化带标题路径的文本
                [index_text(c.header_path, c.content) for c in children])
            writes = build_chunk_writes(doc_id, str(kb_id), children, vectors)
            current = {w.id for w in writes}
            old_ids = [i for i in await pg.child_ids(doc_id) if i not in current]

            backends = {SyncStep.FTS: pg}
            if self._vector_store is not None:
                backends[SyncStep.VECTOR] = VectorSyncBackend(self._vector_store, self._embedder.model_ver)
            report = await sync_chunks(doc_id, writes, old_ids, backends,
                                       max_attempts=self._max_attempts, sleep=self._sleep)

            res.status, res.error_msg = report.doc_status, _error_text(report)
            res.failed_items = failed_items_from(report)
        except Exception as e:  # noqa: BLE001 —— 入库失败必须落状态，不能让文档卡在中间状态
            res.status, res.error_msg, res.failed_items = DocStatus.failed, f"{type(e).__name__}: {e}", []
        await set_status(tenant_id, doc_id, res.status, res.error_msg, res.failed_items)
        await df_stats.mark_stale(tenant_id)  # 已提交的子块可能变（§9.4 a′）：成败都标 stale；永不抛
        return res

    async def _meta(self, doc_id: str, tenant_id: str):
        async with session_scope(tenant_id) as session:           # RLS：别的租户的文档在这里查不到
            row = (await session.execute(
                select(Document.kb_id, Document.filename, Document.storage_key, KnowledgeBase.embed_model_ver)
                .join(KnowledgeBase, KnowledgeBase.id == Document.kb_id)
                .where(Document.id == uuid.UUID(doc_id)))).first()
        if row is None:
            raise IndexingError(f"document {doc_id} 不存在，或不属于租户 {tenant_id}")
        return row
