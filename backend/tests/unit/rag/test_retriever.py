"""M03-④ retriever 核心 UT：RRF 公式/去重/确定性、命中归一、rerank 门控、混合编排的降级矩阵。
全部用 fake，不触碰真实向量库/PG/provider。命中结构复用 vectorstore.SearchHit。"""
import asyncio
import logging
import math
from types import SimpleNamespace

import pytest

from app.core.config.settings import GPUConfig
from app.core.rag.gpu_manager import GPUManager
from app.core.rag.retriever import (
    HybridRetriever,
    RerankError,
    RetrievalConfig,
    RetrievalUnavailable,
    SearchHit,
    apply_rerank,
    as_hit,
    rrf_fuse,
    rrf_scores,
)


def H(cid, score=0.5, content=None, **meta):
    meta = {"kb_id": "kb1", "content": content or f"c-{cid}", **meta}
    return SearchHit(cid, score, meta)


async def ticks(n: int = 10) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


class FakeEmbedder:
    def __init__(self, available=True, error=None):
        self.available, self.error, self.model_ver, self.calls = available, error, "fake-v1", []

    async def embed(self, texts):
        self.calls.append(list(texts))
        if self.error:
            raise self.error
        return [[1.0, 2.0]]


class FakeVector:
    def __init__(self, hits=(), error=None):
        self.hits, self.error, self.calls = list(hits), error, []

    async def search(self, query_vector, k, kb_ids):
        self.calls.append((list(query_vector), k, list(kb_ids)))
        if self.error:
            raise self.error
        return list(self.hits)


class FakeFts:
    def __init__(self, hits=(), error=None):
        self.hits, self.error, self.calls = list(hits), error, []

    async def search(self, query, k, kb_ids):
        self.calls.append((query, k, list(kb_ids)))
        if self.error:
            raise self.error
        return list(self.hits)


class FakeReranker:
    def __init__(self, error=None, indices=None):
        self.error, self.indices, self.calls = error, indices, []

    async def rerank(self, query, docs):
        self.calls.append((query, list(docs)))
        if self.error:
            raise self.error
        if self.indices is not None:                        # 指定 (索引, 分数) 时原样返回
            return list(self.indices)
        n = len(docs)
        return [(i, 1.0 - 0.1 * i) for i in reversed(range(n))]   # 默认：末位最优


def make(vector=None, fts=None, embedder=None, reranker=None, gpu=None, **cfg):
    return HybridRetriever(embedder or FakeEmbedder(), vector or FakeVector(), fts or FakeFts(),
                          reranker=reranker, gpu=gpu,
                          config=RetrievalConfig(**cfg) if cfg else RetrievalConfig())


# ─────────────── RRF ───────────────
def test_rrf_scores_follow_rank_formula():
    s = rrf_scores([[H("a"), H("b"), H("c")], [H("b"), H("d")]])
    assert s["a"] == pytest.approx(1 / 61)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61)        # 双路命中累加
    assert s["c"] == pytest.approx(1 / 63)
    assert s["d"] == pytest.approx(1 / 62)                 # 不在某路 = 该路贡献 0


def test_rrf_fuse_replaces_score_and_keeps_first_road_metadata():
    vec_hit = H("b", 0.8, content="来自向量路")
    fused = rrf_fuse([[vec_hit], [H("b", 3.0), H("a", 2.0)]], top_n=2)
    assert [h.id for h in fused] == ["b", "a"]              # b 双路居首
    assert fused[0].score == pytest.approx(2 / 61)          # b 在两路都是 rank 1
    assert fused[0].content == "来自向量路"                  # 保留首路（向量）的元数据


def test_rrf_dedupes_within_one_road():
    assert rrf_scores([[H("a"), H("a")]]) == {"a": pytest.approx(1 / 61)}


def test_rrf_result_is_independent_of_road_order():
    l1, l2 = [H("a"), H("b")], [H("b"), H("a")]
    assert [h.id for h in rrf_fuse([l1, l2])] == [h.id for h in rrf_fuse([l2, l1])] == ["a", "b"]


def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError):
        rrf_scores([[H("a")]], k=0)


# ─────────────── as_hit / apply_rerank ───────────────
def test_as_hit_coercion():
    obj = as_hit(SimpleNamespace(id="x", doc_id="d", score=0.3, metadata={"content": "hello", "kb_id": "k"}))
    assert (obj.id, obj.doc_id, obj.content, obj.metadata["kb_id"]) == ("x", "d", "hello", "k")
    tup = as_hit(("y", 0.2, {"doc_id": "d2", "content": "cc"}))
    assert (tup.id, tup.score, tup.doc_id, tup.content) == ("y", 0.2, "d2", "cc")
    dic = as_hit({"id": "z", "score": 0.1, "content": "dd"})
    assert (dic.id, dic.content) == ("z", "dd")
    assert as_hit(obj) is obj                                 # 已是 SearchHit：原样返回
    with pytest.raises(ValueError, match="缺 chunk id"):
        as_hit(SimpleNamespace(score=1.0))


async def test_apply_rerank_appends_unreturned_in_original_order():
    rr = FakeReranker(indices=[(2, 0.9)])
    out = await apply_rerank(rr, "q", [H("a"), H("b"), H("c")])
    assert [h.id for h in out] == ["c", "a", "b"] and out[0].score == pytest.approx(0.9)


async def test_apply_rerank_rejects_bad_reranker_output():
    with pytest.raises(RerankError, match="越界"):
        await apply_rerank(FakeReranker(indices=[(5, 1.0)]), "q", [H("a")])
    with pytest.raises(RerankError, match="NaN"):
        await apply_rerank(FakeReranker(indices=[(0, math.nan)]), "q", [H("a")])
    with pytest.raises(RerankError, match="调用失败"):
        await apply_rerank(FakeReranker(error=TimeoutError("slow")), "q", [H("a")])
    assert await apply_rerank(FakeReranker(), "q", []) == []


# ─────────────── hybrid 编排 ───────────────
async def test_hybrid_requires_kb_ids_and_query():
    with pytest.raises(ValueError, match="kb_ids"):
        await make().retrieve("q", kb_ids=[])
    with pytest.raises(ValueError, match="query"):
        await make().retrieve("  ", kb_ids=["kb1"])


async def test_hybrid_fuses_both_roads_with_kb_filter():
    vec = FakeVector([H("a", 0.9), H("b", 0.8, content="来自向量")])
    fts = FakeFts([H("b", 3.0), H("c", 2.0)])
    emb = FakeEmbedder()
    r = await make(vec, fts, emb).retrieve("查询", kb_ids=["kb1", "kb2"], rerank=False)   # 未配 reranker，只验证融合

    assert [h.id for h in r.hits] == ["b", "a", "c"]        # b 双路居首
    assert r.degraded == () and r.rerank_applied is False and r.emb_model == "fake-v1"
    assert emb.calls == [["查询"]]
    assert vec.calls == [([1.0, 2.0], 20, ["kb1", "kb2"])]
    assert fts.calls == [("查询", 20, ["kb1", "kb2"])]
    assert r.hits[0].content == "来自向量"                    # 双路命中的条目保留首路（向量）元数据


async def test_vector_road_failure_degrades_to_fts():
    r = await make(FakeVector(error=RuntimeError("chroma down")), FakeFts([H("c", 2.0)])).retrieve("q", kb_ids=["kb1"])
    assert [h.id for h in r.hits] == ["c"]
    assert r.degraded == ("vector_failed: RuntimeError: chroma down",)


async def test_missing_embedder_skips_vector_road():
    vec = FakeVector([H("a")])
    r = await make(vec, embedder=FakeEmbedder(available=False)).retrieve("q", kb_ids=["kb1"])
    assert vec.calls == [] and r.emb_model is None
    assert r.degraded[0].startswith("vector_disabled")


async def test_query_embedding_failure_degrades_to_fts():
    vec = FakeVector([H("a")])
    emb = FakeEmbedder(error=ConnectionError("provider down"))
    r = await make(vec, embedder=emb).retrieve("q", kb_ids=["kb1"])
    assert vec.calls == [] and r.hits == []
    assert r.degraded[0].startswith("vector_disabled: 查询向量化失败")


async def test_both_roads_failing_raises():
    retriever = make(FakeVector(error=RuntimeError("v")), FakeFts(error=RuntimeError("f")))
    with pytest.raises(RetrievalUnavailable, match="均失败"):
        await retriever.retrieve("q", kb_ids=["kb1"])


async def test_empty_results_are_not_a_failure():
    r = await make().retrieve("q", kb_ids=["kb1"])
    assert r.hits == [] and r.degraded == ()                 # 正常的「没有结果」

async def test_fts_empty_is_logged_not_degraded(caplog):
    with caplog.at_level(logging.INFO, logger="app.core.rag.retriever.hybrid"):
        r = await make().retrieve("q", kb_ids=["kb1"])
    assert r.hits == [] and r.degraded == ()  # 空结果仍不是降级
    assert "fts_empty" in caplog.text  # 但留痕可查（9.7）

async def test_fts_hits_no_empty_log(caplog):
    with caplog.at_level(logging.INFO, logger="app.core.rag.retriever.hybrid"):
        r = await make(fts=FakeFts([H("a")])).retrieve("q", kb_ids=["kb1"])
    assert [h.id for h in r.hits] == ["a"]
    assert "fts_empty" not in caplog.text

async def test_fts_failed_is_not_logged_as_empty(caplog):
    with caplog.at_level(logging.INFO, logger="app.core.rag.retriever.hybrid"):
        r = await make(vector=FakeVector([H("a")]), fts=FakeFts(error=RuntimeError("pg down"))).retrieve("q", kb_ids=["kb1"])
    assert [h.id for h in r.hits] == ["a"]
    assert r.degraded[0].startswith("fts_failed")  # 失败不是空
    assert "fts_empty" not in caplog.text


async def test_rerank_reorders_by_reranker_scores():
    rr = FakeReranker()
    r = await make(FakeVector([H("a"), H("b"), H("c")]), reranker=rr, final_top_k=2).retrieve("q", kb_ids=["kb1"])
    assert r.rerank_applied is True
    assert [h.id for h in r.hits] == ["c", "b"]
    assert [h.score for h in r.hits] == [pytest.approx(0.8), pytest.approx(0.9)]
    assert rr.calls == [("q", ["c-a", "c-b", "c-c"])] and r.degraded == ()


async def test_rerank_disabled_keeps_rrf_order_and_caps_top_k():
    rr = FakeReranker()
    retriever = make(FakeVector([H("c"), H("b"), H("a")]), reranker=rr, final_top_k=2)
    r = await retriever.retrieve("q", kb_ids=["kb1"], rerank=False)
    assert [h.id for h in r.hits] == ["c", "b"] and rr.calls == []
    assert r.rerank_applied is False and r.degraded == ()


async def test_rerank_failure_degrades_gracefully():
    r = await make(FakeVector([H("a"), H("b")]), reranker=FakeReranker(error=TimeoutError("slow"))).retrieve("q", kb_ids=["kb1"])
    assert [h.id for h in r.hits] == ["a", "b"] and r.rerank_applied is False
    assert r.degraded[0].startswith("rerank_failed: ") and "TimeoutError" in r.degraded[0]


async def test_missing_reranker_is_reported_unless_explicitly_off():
    retriever = make(FakeVector([H("a"), H("b")]))
    r = await retriever.retrieve("q", kb_ids=["kb1"])
    assert r.degraded == ("rerank_unavailable: 未配置 reranker",) and r.hits[0].id == "a"
    r2 = await retriever.retrieve("q", kb_ids=["kb1"], rerank=False)
    assert r2.degraded == ()                                 # 主动关闭不算降级


async def test_rerank_waits_for_gpu_slot():
    g = GPUManager(GPUConfig(enabled=True, semaphore_limit=1, unload_idle_minutes=0, enable_local_vlm=False))
    hold, rr = asyncio.Event(), FakeReranker()

    async def holder():
        async with g.slot():
            await hold.wait()

    t = asyncio.create_task(holder())
    await ticks()
    task = asyncio.create_task(make(FakeVector([H("a"), H("b")]), reranker=rr, gpu=g).retrieve("q", kb_ids=["kb1"]))
    await ticks()
    assert rr.calls == []                                    # 唯一名额被占，rerank 等待
    hold.set()
    await t
    assert (await task).rerank_applied is True and rr.calls
    await g.aclose()

# ─────────────── V1：并列信 FTS 路 ───────────────
def test_rrf_fuse_tie_breaks_by_fts_rank_only_when_fts_index_given():
    gold, sib = H("ffffffff-gold"), H("00000000-sib")     # V0 的 id 序会把兄弟排前（镜像并列 = 掷骰）
    vec, fts = [sib, gold], [gold, sib]                    # 向量信兄弟，FTS 信 gold，各一票同分
    assert [h.id for h in rrf_fuse([vec, fts])] == [sib.id, gold.id]              # 默认：V0 契约不变
    assert [h.id for h in rrf_fuse([vec, fts], fts_index=1)] == [gold.id, sib.id]  # V1：信 FTS 路
    assert [h.id for h in rrf_fuse([vec, fts], fts_index=0)] == [sib.id, gold.id]  # 指向哪路就信哪路
    assert [h.id for h in rrf_fuse([vec, fts], fts_index=5)] == [sib.id, gold.id]  # 越界：退回 V0，不抛
    assert [h.id for h in rrf_fuse([vec, fts], fts_index=-1)] == [sib.id, gold.id]
