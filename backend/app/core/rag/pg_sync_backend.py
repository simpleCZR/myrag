"""SyncStep.FTS 的后端：把子块写成 PG chunks 行。

- tsv 是生成列，content_seg 由 Chunk 的监听器从 content 和标题路径派生，与行写入同一事务
- 一行为准：同 id 再写 = 更新这一行，不新增
- tenant_id 由 session_scope 盖章，RLS 会话变量也由它设置
"""
from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import delete, select

from app.core.db import session_scope
from app.core.db.models import Chunk, ChunkType
from app.core.rag.chunking.base import format_header
from app.core.rag.consistency import ChunkWrite, SyncBackend
from sqlalchemy.exc import IntegrityError

def _req(meta: dict, key: str, w: ChunkWrite):
    val = meta.get(key)
    if val is None:
        raise ValueError(f"chunk {w.id} 的 metadata 缺 {key}，不能写 PG")
    return val

def _u(value) -> uuid.UUID:
    return uuid.UUID(str(value))

def fill_row(row: Chunk, w: ChunkWrite) -> Chunk:
    """把一次写入落到 Chunk 行上。纯函数，不碰数据库。

    content 是干净的正文；header_path 进 metadata，由监听器并进 header_seg（标题 A、正文 B，合成 tsv）。没有标题的块不写这个键，
    metadata 只剩 kb_id。"""
    start, end = _req(w.metadata, "text_offset", w)
    row.chunk_type = ChunkType(w.metadata.get("chunk_type", "text"))
    row.kind = w.metadata.get("kind", "child")
    row.seq = _req(w.metadata, "seq", w)
    row.parent_seq = _req(w.metadata, "parent_seq", w)
    row.content = w.content
    row.token_count = len(w.content)
    row.page_no = _req(w.metadata, "page_start", w)
    row.page_end = _req(w.metadata, "page_end", w)
    row.text_offset = start
    row.text_length = end - start
    row.metadata_ = _row_metadata({"kb_id": _req(w.metadata, "kb_id", w)}, w.metadata.get("header_path"))
    row.vector_id = str(w.id)
    return row

def _row_metadata(base: dict, header_path: str | None) -> dict:
    if header_path:
        base["header_path"] = header_path
    return base

class PgChunkSyncBackend:
    def __init__(self, tenant_id: str) -> None:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id 不能为空：chunks 行必须有租户")
        self.tenant_id = tenant_id

    async def apply(self, upserts: Sequence[ChunkWrite], deletes: Sequence[str]) -> int:
        ids = [uuid.UUID(str(w.id)) for w in upserts]
        del_ids = [uuid.UUID(str(d)) for d in deletes]
        try:
            async with session_scope(self.tenant_id) as session:
                if del_ids:                                # 先删后写，防旧内容复活
                    await session.execute(delete(Chunk).where(Chunk.id.in_(del_ids)))
                if not ids:
                    return 0
                found = await session.scalars(select(Chunk).where(Chunk.id.in_(ids)))
                existing = {c.id: c for c in found}
                for w in upserts:
                    cid = uuid.UUID(str(w.id))
                    row = existing.get(cid)
                    if row is None:
                        row = Chunk(id=cid, doc_id=uuid.UUID(str(w.doc_id)))
                        session.add(row)
                    fill_row(row, w)
                return len(upserts)
        except IntegrityError as e:
            # 最常见的来源：同位置换了内容 → 得到新 id → 与旧行争 (doc_id, kind, seq)。
            # 幂等只对"同内容重跑"成立；换内容必须先把旧子块 id 放进 deletes。
            raise ValueError(
                f"chunks 写入被数据库拒绝，事务已回滚。如果是同位置换了内容，"
                f"重写前必须先把旧子块 id 放进 deletes 先删旧行。原因: {e.orig}") from e

    async def child_ids(self, doc_id: str) -> list[str]:
        """该文档现有子块的 id。重写前取出来交给 deletes，避免新旧行争 (doc_id, kind, seq)。"""
        async with session_scope(self.tenant_id) as session:
            rows = await session.scalars(
                select(Chunk.id).where(Chunk.doc_id == _u(doc_id), Chunk.kind == "child")
                .order_by(Chunk.seq))
            return [str(i) for i in rows]

    async def replace_parents(self, doc_id: str, parents: Sequence) -> int:
        """整篇替换父块行。父块只落 PG，不进 FTS 和向量库。"""
        for c in parents:
            if c.id is None:
                raise ValueError("父块缺 id：必须先 TextChunker.build_ids")
        async with session_scope(self.tenant_id) as session:
            await session.execute(
                delete(Chunk).where(Chunk.doc_id == _u(doc_id), Chunk.kind == "parent"))
            for c in parents:
                session.add(Chunk(
                    id=_u(c.id), doc_id=_u(doc_id), chunk_type=ChunkType.text, kind="parent",
                    seq=c.seq, content=c.content, token_count=len(c.content),
                    page_no=c.page_no[0], page_end=c.page_no[1],
                    text_offset=c.text_offset[0], text_length=c.text_offset[1] - c.text_offset[0],
                    metadata_=_row_metadata({}, format_header(c.header_path))))
            return len(parents)
