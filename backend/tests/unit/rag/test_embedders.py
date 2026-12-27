"""M03-③ embedders UT：分批保序、严格校验、GPU 槽位、向量 SyncBackend、chunk → 检索端到端。"""
import asyncio

import pytest

from app.core.config.settings import GPUConfig
from app.core.models.factory import get_text_embedder
from app.core.rag.chunking import TextChunker
from app.core.rag.consistency import SyncStep, sync_chunks
from app.core.rag.embedders import (
    CapabilityMissingError, EmbeddingError, TextEmbeddingService, VectorSyncBackend, build_chunk_writes, embed_texts,
)
from app.core.rag.gpu_manager import GPUManager
from app.core.rag.vectorstore import ChromaVectorStore


class FakeEmbedder:
    model_ver = "fake-v1"

    def __init__(self, result=None, fail=False):
        self.calls: list[list[str]] = []
        self.result, self.fail = result, fail

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise ConnectionError("provider down")
        if self.result is not None:
            return self.result(texts)
        return [[float(len(t)), float(sum(t.encode()) % 97)] for t in texts]


class FakeCollection:
    def __init__(self):
        self.items = {}

    def count(self):
        return len(self.items)

    def upsert(self, ids, embeddings, metadatas, documents=None):
        for i, e, m in zip(ids, embeddings, metadatas):
            self.items[i] = (list(e), dict(m))

    def delete(self, ids=None):
        for i in ids or []:
            self.items.pop(i, None)

    def query(self, query_embeddings, n_results, where=None):
        assert where is not None, "禁止无租户过滤的检索"
        assert "$and" not in where or len(where["$and"]) >= 2, "Chroma 要求 $and 至少两个子表达式"
        allowed = set(where["kb_id"]["$in"])
        out = {"ids": [], "metadatas": [], "distances": []}
        for q in query_embeddings:
            cands = sorted(((i, v, m) for i, (v, m) in self.items.items() if m["kb_id"] in allowed),
                           key=lambda t: -sum(x * y for x, y in zip(q, t[1])))[:n_results]
            out["ids"].append([c[0] for c in cands])
            out["metadatas"].append([dict(c[2]) for c in cands])
            out["distances"].append([0.5] * len(cands))
        return out


async def ticks(n: int = 10) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


# ─────────────── batch ───────────────
async def test_batching_preserves_order():
    emb = FakeEmbedder()
    texts = [f"t{i}" for i in range(10)]
    vecs = await embed_texts(emb, texts, batch_size=4)
    assert [len(c) for c in emb.calls] == [4, 4, 2]
    assert [int(v[0]) for v in vecs] == [len(t) for t in texts]        # 与输入逐条对齐


async def test_empty_input_makes_no_call():
    emb = FakeEmbedder()
    assert await embed_texts(emb, []) == [] and emb.calls == []


async def test_wrong_batch_count_rejected():
    emb = FakeEmbedder(result=lambda ts: [[1.0]] * (len(ts) - 1))
    with pytest.raises(EmbeddingError, match="数量不符"):
        await embed_texts(emb, ["a", "b"])


async def test_dim_mismatch_rejected():
    def uneven(texts):
        return [[1.0, 2.0, 3.0] if i else [1.0, 2.0] for i in range(len(texts))]
    emb = FakeEmbedder(result=uneven)
    with pytest.raises(EmbeddingError, match="维度不一致"):
        await embed_texts(emb, ["a", "b"])



async def test_provider_error_is_wrapped():
    emb = FakeEmbedder(fail=True)
    with pytest.raises(EmbeddingError, match="ConnectionError") as ei:
        await embed_texts(emb, ["a"])
    assert isinstance(ei.value.__cause__, ConnectionError)


# ─────────────── service ───────────────
async def test_service_waits_for_gpu_slot():
    g = GPUManager(GPUConfig(enabled=True, semaphore_limit=1, unload_idle_minutes=0, enable_local_vlm=False))
    emb, hold = FakeEmbedder(), asyncio.Event()

    async def holder():
        async with g.slot():
            await hold.wait()

    t_hold = asyncio.create_task(holder())
    await ticks()
    task = asyncio.create_task(TextEmbeddingService(emb, gpu=g, batch_size=8).embed(["a", "b"]))
    await ticks()
    assert emb.calls == []                                             # 唯一名额被占，embedding 等待
    hold.set()
    await t_hold
    await task
    assert emb.calls == [["a", "b"]]


def test_missing_capability():
    svc = TextEmbeddingService(None)
    assert svc.available is False
    with pytest.raises(CapabilityMissingError):
        svc.model_ver


async def test_service_built_from_factory():
    svc = TextEmbeddingService.from_components()
    assert svc.available and svc.model_ver == get_text_embedder().model_ver
    v = await svc.embed(["hello"])
    assert len(v) == 1 and len(v[0]) > 0


# ─────────────── writes ───────────────
def _children():
    parents, children = TextChunker().split([{"type": "text", "text": "句子。" * 200, "page_no": 1}])
    TextChunker().build_ids("docA", parents + children)
    return children


def test_build_chunk_writes():
    children = _children()
    vecs = [[float(i), 1.0] for i in range(len(children))]
    writes = build_chunk_writes("docA", "kb9", children, vecs)
    assert [w.id for w in writes] == [str(c.id) for c in children]
    w = writes[0]
    assert w.metadata["kb_id"] == "kb9" and w.metadata["parent_seq"] == children[0].parent_seq
    assert w.metadata["text_offset"] == children[0].text_offset
    assert w.embedding == [0.0, 1.0] and w.content == children[0].content


def test_build_chunk_writes_validates():
    children = _children()
    with pytest.raises(ValueError, match="kb_id"):
        build_chunk_writes("docA", "", children, [[1.0]] * len(children))
    with pytest.raises(ValueError, match="不符"):
        build_chunk_writes("docA", "kb9", children, [[1.0]])


# ─────────────── vector backend ───────────────
def _backend(model_ver="fake-v1"):
    col = FakeCollection()
    return VectorSyncBackend(ChromaVectorStore(col, model_ver), model_ver), col


async def test_vector_backend_applies():
    from app.core.rag.consistency import ChunkWrite
    backend, col = _backend()
    await backend.apply([ChunkWrite(id="old1", doc_id="d0", content="x", embedding=[0.0, 1.0],
                                   metadata={"kb_id": "kb9"})], [])
    children = _children()
    writes = build_chunk_writes("docA", "kb9", children, [[float(i), 1.0] for i in range(len(children))])
    n = await backend.apply(writes, ["old1"])
    assert n == len(writes) + 1
    assert col.count() == len(children) and "old1" not in col.items
    meta = col.items[writes[0].id][1]
    assert meta["kb_id"] == "kb9" and meta["emb_ver"] == "fake-v1" and meta["content"] == writes[0].content



async def col_upsert_seed(backend, ids):
    from app.core.rag.consistency import ChunkWrite
    await backend.apply([ChunkWrite(id=i, doc_id="d0", content="x", embedding=[0.0, 1.0],
                                   metadata={"kb_id": "kb9"}) for i in ids], [])


async def test_vector_backend_validates_before_any_write():
    backend, col = _backend()
    from app.core.rag.consistency import ChunkWrite
    good = ChunkWrite(id="ok", doc_id="d1", content="c", embedding=[1.0], metadata={"kb_id": "kb1"})
    with pytest.raises(ValueError, match="kb_id"):
        await backend.apply([good, ChunkWrite(id="bad", doc_id="d1", content="c", embedding=[1.0], metadata={})], [])
    assert col.count() == 0                                           # 整批校验，一条不写
    with pytest.raises(ValueError, match="缺向量"):
        await backend.apply([ChunkWrite(id="x", doc_id="d1", content="c", metadata={"kb_id": "kb1"})], [])


# ─────────────── 端到端 ───────────────
async def test_end_to_end_chunks_to_search():
    children = _children()
    svc = TextEmbeddingService(FakeEmbedder(), batch_size=5)
    vecs = await svc.embed([c.content for c in children])
    writes = build_chunk_writes("docA", "kb9", children, vecs)
    backend, col = _backend(svc.model_ver)
    report = await sync_chunks("docA", writes, backends={SyncStep.VECTOR: backend}, steps=(SyncStep.VECTOR,))
    assert report.doc_status.value == "indexed" and col.count() == len(children)

    hits = await ChromaVectorStore(col, svc.model_ver).search(vecs[0], 3, ["kb9"])
    assert hits[0].id == str(children[0].id)
    assert hits[0].metadata["text_offset"] == children[0].text_offset    # 偏移经编码/解码无损
    assert hits[0].metadata["parent_seq"] == children[0].parent_seq
