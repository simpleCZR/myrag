"""M03-② vectorstore UT：租户策略、Chroma 适配（duck-typed collection）、幂等、版本/维度守卫。"""
import math

import pytest

from app.core.rag.vectorstore import ChromaVectorStore, VectorItem, collection_name, kb_filter

VER = "fake-v1"


def cos(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return 0.0 if not na or not nb else sum(x * y for x, y in zip(a, b)) / (na * nb)


class FakeCollection:
    """模拟 chroma collection 的最小行为，不依赖 chromadb。"""
    def __init__(self):
        self.items: dict[str, tuple[list[float], dict]] = {}
        self.upsert_calls = 0
        self.wheres: list = []

    def count(self) -> int:
        return len(self.items)

    def upsert(self, ids, embeddings, metadatas, documents=None):
        self.upsert_calls += 1
        for i, e, m in zip(ids, embeddings, metadatas):
            assert all(isinstance(v, (bool, int, float, str)) for v in m.values()), "metadata 必须是扁平标量"
            self.items[i] = (list(e), dict(m))

    def delete(self, ids=None):
        for i in ids or []:
            self.items.pop(i, None)

    def query(self, query_embeddings, n_results, where=None):
        assert where is not None, "禁止无租户过滤的检索"
        assert "$and" not in where or len(where["$and"]) >= 2, "Chroma 要求 $and 至少两个子表达式"
        self.wheres.append(where)
        allowed = set(where["kb_id"]["$in"])
        cands = [(i, v, m) for i, (v, m) in self.items.items() if m["kb_id"] in allowed]
        out = {"ids": [], "metadatas": [], "distances": []}
        for q in query_embeddings:
            ranked = sorted(cands, key=lambda t: -cos(q, t[1]))[:n_results]
            out["ids"].append([t[0] for t in ranked])
            out["metadatas"].append([dict(t[2]) for t in ranked])
            out["distances"].append([1.0 - cos(q, t[1]) for t in ranked])
        return out


def item(i, kb="kb1", vec=(1.0, 0.0), **meta) -> VectorItem:
    return VectorItem(id=i, embedding=list(vec),
                      metadata={"doc_id": "d1", "kb_id": kb, "content": f"text {i}",
                                "text_offset": (0, 10), "parent_seq": None, **meta})


@pytest.fixture
def store():
    col = FakeCollection()
    return ChromaVectorStore(col, VER), col


# ─────────────── 租户策略 ───────────────
def test_collection_name_binds_model_ver():
    assert collection_name("bge-m3/v1") == "rag_text_bge-m3_v1"
    assert collection_name("fake-v1", "image") == "rag_image_fake-v1"
    with pytest.raises(ValueError):
        collection_name("  ")
    with pytest.raises(ValueError):
        collection_name("v1", "audio")


def test_kb_filter_dedupes_and_rejects_empty():
    assert kb_filter(["kb1", "kb2", "kb1"]) == {"kb_id": {"$in": ["kb1", "kb2"]}}

    with pytest.raises(ValueError, match="禁止"):
        kb_filter([])


# ─────────────── 写：编码 / 守卫 / 幂等 ───────────────
async def test_upsert_then_search_round_trip(store):
    s, col = store
    n = await s.upsert_many([item("a"), item("b", vec=(0.9, 0.1)), item("c", kb="kb2")])
    assert n == 3 and col.count() == 3 and s.collection_name == "rag_text_fake-v1"
    # kb1 里 a 最贴近 query，b 次之；kb2 的 c 被过滤掉
    hits = await s.search([1.0, 0.0], 5, ["kb1"])
    assert [h.id for h in hits] == ["a", "b"]
    assert all(h.score > 0 for h in hits) and hits[0].score >= hits[1].score
    assert col.wheres == [{"kb_id": {"$in": ["kb1"]}}]
    h = hits[0]
    assert h.metadata["text_offset"] == (0, 10) and h.metadata["parent_seq"] is None   # 解码还原
    assert h.content == "text a" and h.doc_id == "d1"


async def test_upsert_is_idempotent_by_id(store):
    s, col = store
    await s.upsert_many([item("a")])
    await s.upsert_many([item("a", vec=(0.0, 1.0))])
    assert col.count() == 1 and col.items["a"][0] == [0.0, 1.0]          # 同 id 覆盖而非新增
    assert await s.delete_many(["a"]) == 1 and col.count() == 0
    assert await s.delete_many([]) == 0


async def test_emb_ver_mismatch_rejected_before_write(store):
    s, col = store
    with pytest.raises(ValueError, match="embedding 版本"):
        await s.upsert_many([item("a"), item("b", emb_ver="other-v9")])
    assert col.count() == 0                                             # 整批不写，杜绝静默混检


async def test_dim_mismatch_rejected(store):
    s, col = store
    with pytest.raises(ValueError, match="维度"):
        await s.upsert_many([item("a"), item("b", vec=(1.0, 0.0, 0.0))])
    assert col.count() == 0


async def test_unsupported_metadata_rejected(store):
    s, _ = store
    with pytest.raises(ValueError, match="不支持的 metadata"):
        await s.upsert_many([item("a", tags=["x", "y"])])


async def test_search_many_returns_one_list_per_query(store):
    s, _ = store
    await s.upsert_many([item("a"), item("b", vec=(0.0, 1.0))])
    res = await s.search_many([(1.0, 0.0), (0.0, 1.0)], 1, ["kb1"])
    assert [[h.id for h in r] for r in res] == [["a"], ["b"]]


def test_unknown_chroma_mode_rejected_without_chromadb():
    class Cfg:
        mode = "embedded", "server"  # 占位避免误用
    class Bad:
        mode = "weird"
    with pytest.raises(ValueError, match="chroma.mode"):
        ChromaVectorStore.from_settings(Bad(), VER)


async def test_vectorstore_protocol_satisfied(store):
    s, _ = store
    from app.core.rag.vectorstore.base import VectorStore
    assert isinstance(s, VectorStore)
