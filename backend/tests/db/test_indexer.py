"""indexer 端到端（需要 PG 运行）：真实解析、切分、两步写入和状态回写，模型与向量库用假实现。"""

import uuid

import pytest
from sqlalchemy import text

from app.core.db import dispose_engine, init_engine, session_scope
from app.core.db.models import DocStatus
from app.core.rag.chunking import ChunkConfig
from app.core.rag.embedders.service import TextEmbeddingService
from app.core.rag.indexer import DocumentIndexer
from app.core.rag.loaders.plain_text import TextLoader
from app.core.rag.retriever.fts import PGFtsSearch
from app.core.rag.vectorstore import ChromaVectorStore
from app.storage.local import LocalObjectStore

T = "t_idx"
TEXT = "GPU 配置说明。第二句内容。" * 20

class MemoryCollection:
    """chroma collection 的内存假实现，只需要 indexer 用到的三个方法。"""

    def __init__(self):
        self.items: dict = {}

    def count(self):
        return len(self.items)

    def upsert(self, ids, embeddings, metadatas, documents=None):
        for i, e, m in zip(ids, embeddings, metadatas):
            self.items[i] = (list(e), dict(m))

    def delete(self, ids=None):
        for i in ids or []:
            self.items.pop(i, None)

class FakeEmbed:
    model_ver = "fake-v1"

    async def embed(self, texts):
        return [[float(len(t)), 1.0] for t in texts]


class DownCollection(MemoryCollection):
    def upsert(self, ids, embeddings, metadatas, documents=None):
        raise ConnectionError("chroma down")


@pytest.fixture
async def engine():
    init_engine()
    yield
    await dispose_engine()


def _scope():
    return session_scope(T)


async def _doc(kb_ver: str = "fake-v1") -> tuple[uuid.UUID, uuid.UUID]:
    kb, doc = uuid.uuid4(), uuid.uuid4()
    async with session_scope(T) as s:
        await s.execute(text(
            "insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver)"
            " values (:kb, :t, :name, '', :v)"), {"kb": kb, "t": T, "name": f"kb-{kb}", "v": kb_ver})
        await s.execute(text(
            "insert into documents(id, tenant_id, kb_id, filename, storage_key, mime_type, size_bytes,"
            " content_hash, status, error_msg, failed_items)"
            " values (:d, :t, :kb, 'a.txt', :key, 'text/plain', 1, 'h', 'uploading', '', '[]')"),
            {"d": doc, "t": T, "kb": kb, "key": f"documents/{T}/{doc}.txt"})
    return kb, doc


async def _drop(kb: uuid.UUID) -> None:
    async with session_scope(T) as s:
        await s.execute(text("delete from knowledge_bases where id = :kb"), {"kb": kb})


async def _doc_row(doc: uuid.UUID):
    async with session_scope(T) as s:
        return (await s.execute(text(
            "select status::text, error_msg, failed_items from documents where id = :d"), {"d": doc})).first()


async def _counts(doc: uuid.UUID):
    async with session_scope(T) as s:
        return (await s.execute(text(
            "select kind, count(*) from chunks where doc_id = :d group by kind order by kind"), {"d": doc})).all()


async def _hits(kb: uuid.UUID):
    # 查询词必须出现在每一个子块里，断言"子块两处都有"才成立。
    # 不能用"配置"：全文 300 字按 200 硬切后，最后一个子块只有"第二句内容。"，不含它。
    return await PGFtsSearch(_scope).search("内容", 50, [str(kb)])

def _indexer(tmp_path, col=None, **kw) -> DocumentIndexer:
    return DocumentIndexer(loader=TextLoader(), embedder=TextEmbeddingService(FakeEmbed(), batch_size=8),
                           object_store=LocalObjectStore(tmp_path),
                           vector_store=ChromaVectorStore(col or MemoryCollection(), "fake-v1"),
                           chunk_config=ChunkConfig(parent_size=200, child_size=50), **kw)


async def test_index_txt_end_to_end(engine, tmp_path):
    kb, doc = await _doc()
    try:
        await LocalObjectStore(tmp_path).put(f"documents/{T}/{doc}.txt", TEXT.encode())
        col = MemoryCollection()
        res = await _indexer(tmp_path, col).index(str(doc), T)

        assert res.status is DocStatus.indexed and res.error_msg == "" and res.failed_items == []
        assert res.parents >= 1 and res.children >= 2
        assert tuple(await _doc_row(doc)) == ("indexed", "", [])

        counts = dict(await _counts(doc))                     # 父块只在 PG，子块两处都有
        assert counts == {"parent": res.parents, "child": res.children}
        assert set(col.items) == {h.id for h in await _hits(kb)} and len(col.items) == res.children

        async with session_scope(T) as s:                      # 子块指回父块，父块不进 FTS
            rows = (await s.execute(text(
                "select kind, parent_seq is not null, tsv::text <> '' from chunks"
                " where doc_id = :d order by kind, seq"), {"d": doc})).all()
        assert all(r[1] for r in rows if r.kind == "child")
        assert not any(r[2] for r in rows if r.kind == "parent") and all(r[2] for r in rows if r.kind == "child")
    finally:
        await _drop(kb)


async def test_reindex_same_and_changed_content(engine, tmp_path):
    kb, doc = await _doc()
    try:
        store, col = LocalObjectStore(tmp_path), MemoryCollection()
        key = f"documents/{T}/{doc}.txt"
        ix = _indexer(tmp_path, col)
        await store.put(key, TEXT.encode())
        first = await ix.index(str(doc), T)
        again = await ix.index(str(doc), T)                   # 同内容重跑：不新增、不删丢
        assert again.status is DocStatus.indexed and again.children == first.children
        assert dict(await _counts(doc))["child"] == first.children and col.count() == first.children
        assert {h.id for h in await _hits(kb)} == set(col.items)

        await store.put(key, (TEXT + "\n\n全新章节内容。" * 30).encode())
        third = await ix.index(str(doc), T)                   # 换内容：旧子块先删，不撞位置约束
        assert third.status is DocStatus.indexed and third.children > first.children
        assert dict(await _counts(doc))["child"] == third.children and col.count() == third.children
        assert {h.id for h in await _hits(kb)} == set(col.items)
    finally:
        await _drop(kb)


async def test_model_ver_mismatch_and_empty_doc_fail(engine, tmp_path):
    kb, doc = await _doc(kb_ver="other-v9")                   # 知识库固化的是另一个模型版本
    try:
        await LocalObjectStore(tmp_path).put(f"documents/{T}/{doc}.txt", TEXT.encode())
        res = await _indexer(tmp_path).index(str(doc), T)
        assert res.status is DocStatus.failed and "红线 10" in res.error_msg
        assert tuple(await _doc_row(doc))[:2] == ("failed", res.error_msg)
        assert await _counts(doc) == []                       # 一行都没写
    finally:
        await _drop(kb)

    kb, doc = await _doc()
    try:
        await LocalObjectStore(tmp_path).put(f"documents/{T}/{doc}.txt", b"   \n \f ")
        res = await _indexer(tmp_path).index(str(doc), T)
        assert res.status is DocStatus.failed and "无内容" in res.error_msg
        assert (await _doc_row(doc))[0] == "failed" and await _counts(doc) == []
    finally:
        await _drop(kb)


async def test_vector_failure_is_partial_with_failed_items(engine, tmp_path):
    kb, doc = await _doc()
    try:
        await LocalObjectStore(tmp_path).put(f"documents/{T}/{doc}.txt", TEXT.encode())
        res = await _indexer(tmp_path, DownCollection(), max_attempts=1).index(str(doc), T)

        assert res.status is DocStatus.partial and "ConnectionError" in res.error_msg
        assert {i["step"] for i in res.failed_items} == {"vector"} and len(res.failed_items) == res.children
        row = await _doc_row(doc)
        assert row[0] == "partial" and row[2] == res.failed_items
        hits = await _hits(kb)                                # FTS 这一路照常可用
        assert len(hits) == res.children
    finally:
        await _drop(kb)
