"""两个写后端：UUID → 字符串 id 的转换、PG 行的字段映射、缺字段拒绝。"""

import pytest

from app.core.db.models import Chunk, ChunkType
from app.core.rag.consistency import ChunkWrite
from app.core.rag.embedders.vector_backend import VectorSyncBackend
from app.core.rag.pg_sync_backend import fill_row
from app.core.rag.vectorstore import ChromaVectorStore
from app.core.utils.ids import deterministic_uuid

CID = deterministic_uuid("d1", "child", "10", "GPU 配置说明")
HEADER = "运维手册 > GPU 配置"

def meta(**over):
    base = {"kb_id": "kb1", "chunk_id": str(CID), "kind": "child", "chunk_type": "text",
            "seq": 3, "parent_seq": 1, "page_start": 1, "page_end": 2, "text_offset": (10, 18),
            "header_path": HEADER}
    return {**base, **over}

def write(m, embedding=(1.0,)) -> ChunkWrite:
    return ChunkWrite(id=str(CID), doc_id="d1", content="GPU 配置说明", embedding=list(embedding), metadata=m)

class _Col:
    def __init__(self):
        self.data: dict = {}

    def upsert(self, ids, embeddings, metadatas, documents=None):
        self.data.update({i: dict(m) for i, m in zip(ids, metadatas)})

async def test_vector_backend_converts_uuid_id_to_str():
    col = _Col()
    await VectorSyncBackend(ChromaVectorStore(col, "fake-v1"), "fake-v1").apply([write(meta())], [])
    assert list(col.data) == [str(CID)]                 # chroma 里的 id = UUID 的字符串形式
    assert col.data[str(CID)]["chunk_id"] == str(CID) and col.data[str(CID)]["emb_ver"] == "fake-v1"
    assert col.data[str(CID)]["header_path"] == HEADER   # 字符串，Chroma 原样接受

async def test_vector_backend_refuses_missing_kb_id_or_embedding():
    backend = VectorSyncBackend(ChromaVectorStore(_Col(), "fake-v1"), "fake-v1")
    with pytest.raises(ValueError, match="kb_id"):
        m = meta()
        del m["kb_id"]
        await backend.apply([write(m)], [])
    with pytest.raises(ValueError, match="缺向量"):
        await backend.apply([write(meta(), embedding=())], [])

def test_row_from_write_maps_fields():
    row = fill_row(Chunk(), write(meta()))
    assert row.kind == "child" and row.chunk_type is ChunkType.text
    assert row.seq == 3 and row.parent_seq == 1
    assert row.page_no == 1 and row.page_end == 2
    assert row.text_offset == 10 and row.text_length == 8
    assert row.token_count == 8 and row.vector_id == str(CID)
    assert row.metadata_ == {"kb_id": "kb1", "header_path": HEADER}
    assert row.content == "GPU 配置说明"             # 正文不带标题

def test_row_without_header_keeps_metadata_minimal():
    m = meta()
    del m["header_path"]                                 # 老数据、无标题文档
    assert fill_row(Chunk(), write(m)).metadata_ == {"kb_id": "kb1"}

@pytest.mark.parametrize("missing", ["seq", "parent_seq", "page_end", "text_offset", "kb_id"])
def test_row_from_write_refuses_incomplete_metadata(missing):
    m = meta()
    del m[missing]
    with pytest.raises(ValueError, match=missing):
        fill_row(Chunk(), write(m))
