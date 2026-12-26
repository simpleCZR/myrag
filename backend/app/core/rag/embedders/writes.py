"""Chunker 输出 + 向量 → ChunkWrite。
只子块进 FTS / 向量；父块由 indexer 直接写 PG chunks 行（供 LLM 上下文），不走三写。"""
from __future__ import annotations

from collections.abc import Sequence

from app.core.rag.chunking.base import Chunk
from app.core.rag.consistency import ChunkWrite


def build_chunk_writes(doc_id: str, kb_id: str, children: Sequence[Chunk],
                       child_embeddings: Sequence[Sequence[float]]) -> list[ChunkWrite]:
    if not kb_id:
        raise ValueError("kb_id 不能为空")
    if len(children) != len(child_embeddings):
        raise ValueError(f"子块数与向量数不符: {len(children)} / {len(child_embeddings)}")
    out = []
    for c, vec in zip(children, child_embeddings):
        if not c.id:
            raise ValueError("子块缺 id：必须先 TextChunker.build_ids")
        out.append(ChunkWrite(
            id=str(c.id), doc_id=doc_id, content=c.content, embedding=list(vec),
            metadata={"kb_id": kb_id, "chunk_id": str(c.id), "kind": "child", "chunk_type": "text",
                      "seq": c.seq, "parent_seq": c.parent_seq,
                      "page_start": c.page_no[0], "page_end": c.page_no[1],
                      "text_offset": c.text_offset}))

    return out
