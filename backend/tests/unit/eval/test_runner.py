"""runner：用检索层 fake 装 HybridRetriever，钉口径——严格/宽松两种 recall、失败记 None 不是 0、
top_k 不被 final_top_k 截断、rerank 开关、按 tag 分层、报告自包含可序列化、ROUTES 与 TurnRoute 一致。"""

import json
from types import SimpleNamespace

import pytest

from app.core.agent.nodes import TurnRoute
from app.core.eval.golden import ROUTES, GoldenItem
from app.core.eval.runner import run_golden
from app.core.rag.retriever import HybridRetriever, RetrievalConfig, SearchHit


def hit(cid: str, doc: str | None = None, score: float = 0.5) -> SearchHit:
    meta = {"content": f"c-{cid}"}
    if doc:
        meta["doc_id"] = doc
    return SearchHit(cid, score, meta)


class Embedder:
    available, model_ver = True, "fake-v1"

    async def embed(self, texts):
        return [[1.0]]


class Road:
    def __init__(self, hits=(), error=None):
        self.hits, self.error, self.calls = list(hits), error, []

    async def search(self, query, k, kb_ids):
        self.calls.append((query, k, list(kb_ids)))
        if self.error:
            raise self.error
        return list(self.hits)


class Reranker:
    def __init__(self):
        self.calls = []

    async def rerank(self, query, docs):
        self.calls.append(list(docs))
        return [(1, 0.9), (0, 0.8), (2, 0.7)]  # b 升首：q1 的相关项 b 原本第 2，重排后第 1


def make(vec_hits=(), fts_hits=(), vec_error=None, fts_error=None, reranker=None, **cfg) -> HybridRetriever:
    return HybridRetriever(Embedder(), Road(vec_hits, vec_error), Road(fts_hits, fts_error),
                           reranker=reranker, config=RetrievalConfig(**cfg))


class SpyRetriever:
    """鸭子类型的 retriever：只记录传入的 top_k / kb_ids（retrieve 的 top_k 只截融合结果，路调用里观测不到）。"""

    def __init__(self, final_top_k: int):
        self.config = SimpleNamespace(final_top_k=final_top_k, vector_top_k=20, fts_top_k=20)
        self.calls: list[tuple[str, list[str], int]] = []

    async def retrieve(self, query, *, kb_ids, top_k=None, rerank=None):
        self.calls.append((query, list(kb_ids), top_k))
        return SimpleNamespace(hits=HITS, degraded=(), rerank_applied=False)


ITEMS = [
    GoldenItem("q1", "年假几天", ("kb",), ("b",), ("d-b",), "rag", ("keyword",)),
    GoldenItem("q2", "报销流程", ("kb",), (), ("d-zz",), None, ("semantic",)),
    GoldenItem("q3", "你好", ("kb",), ("a",), (), "chitchat", ("semantic",)),
]
HITS = [hit("a", "d-a"), hit("b", "d-b"), hit("c", "d-c")]


async def test_scores_both_relevance_levels_and_stratifies_by_tag():
    rep = await run_golden(make(HITS, enable_rerank=False), ITEMS, k=3, route_fn=lambda q: "rag")
    by_id = {r.id: r for r in rep.items}
    assert (by_id["q1"].recall_chunk, by_id["q1"].recall_doc, by_id["q1"].mrr_chunk) == (1.0, 1.0, 0.5)  # b 排第 2
    assert (by_id["q2"].recall_chunk, by_id["q2"].recall_doc, by_id["q2"].mrr_chunk) == (None, 0.0, None)  # 没标 chunk
    assert (by_id["q3"].recall_chunk, by_id["q3"].recall_doc) == (1.0, None)  # 没标 doc
    s = rep.summary()
    assert (s["n"], s["failed"], s["recall_chunk"], s["recall_doc"], s["mrr_chunk"]) == (3, 0, 1.0, 0.5, 0.75)
    assert (s["degraded_rate"], s["rerank_rate"], s["route_accuracy"]) == (0.0, 0.0, 0.5)  # q2 无标签跳过，q3 错
    assert rep.summary("keyword")["recall_chunk"] == 1.0 and rep.summary("semantic")["n"] == 2
    assert rep.summary("semantic")["recall_doc"] == 0.0  # 只对有 doc 标签的条目平均
    assert rep.tags() == ["keyword", "semantic"]
    assert (rep.meta["k"], rep.meta["top_k"], rep.meta["per_road_k"], rep.meta["n_items"]) == (3, 8, [20, 20], 3)  # k=3 仍取 final_top_k=8


async def test_failure_is_none_not_zero_and_keeps_route_prediction():
    both_down = make(vec_error=RuntimeError("v"), fts_error=RuntimeError("f"))
    rep = await run_golden(both_down, ITEMS[:1], k=5, route_fn=lambda q: "rag")
    r = rep.items[0]
    assert (r.recall_chunk, r.recall_doc, r.mrr_chunk, r.rerank_applied) == (None, None, None, None)
    assert r.degraded == () and r.error.startswith("RetrievalUnavailable: ") and not r.ok
    assert (r.expected_route, r.predicted_route) == ("rag", "rag")
    assert rep.summary() == {"n": 1, "failed": 1, "recall_chunk": None, "recall_doc": None, "mrr_chunk": None,
                             "degraded_rate": None, "rerank_rate": None, "route_accuracy": 1.0}
    one_down = make(fts_hits=[hit("c", "d-c")], vec_error=RuntimeError("v"))
    r = (await run_golden(one_down, ITEMS[:1], k=3)).items[0]
    assert r.ok and r.degraded[0].startswith("vector_failed") and r.recall_chunk == 0.0  # 一路挂：有结果但没召回


async def test_top_k_is_at_least_final_top_k_and_kb_ids_pass_through():
    spy = SpyRetriever(final_top_k=8)
    await run_golden(spy, ITEMS[:1], k=5)
    await run_golden(spy, ITEMS[:1], k=10)
    assert [c[2] for c in spy.calls] == [8, 10]  # k=5 取 final_top_k=8；k=10 > final_top_k 用 k
    assert all(c[1] == ["kb"] for c in spy.calls)  # kb_ids 原样透传
    with pytest.raises(ValueError, match="k 必须"):
        await run_golden(spy, ITEMS[:1], k=0)
    with pytest.raises(ValueError, match="为空"):
        await run_golden(spy, [], k=3)


async def test_rerank_applied_and_scores_follow_reranker():
    rr = Reranker()
    rep = await run_golden(make(HITS, enable_rerank=True, final_top_k=3, reranker=rr), ITEMS[:1], k=3)
    r = rep.items[0]
    assert r.rerank_applied is True and r.degraded == () and r.recall_chunk == 1.0  # b 升到第 1
    assert r.mrr_chunk == 1.0 and len(rr.calls) == 1 and rep.summary()["rerank_rate"] == 1.0


async def test_report_json_roundtrip_keeps_cjk_and_meta():
    rep = await run_golden(make(HITS, enable_rerank=False), ITEMS, k=3, meta={"capabilities": {"reranker": "ok"}})
    text = rep.to_json()
    assert "年假几天" in text  # 报告自包含：带 query 原文，ensure_ascii=False
    back = json.loads(text)
    assert back["summary"]["n"] == 3 and back["by_tag"]["keyword"]["recall_chunk"] == 1.0
    assert back["items"][0]["tags"] == ["keyword"] and back["items"][0]["expected_route"] == "rag"
    assert back["meta"]["capabilities"] == {"reranker": "ok"} and back["meta"]["top_k"] == 8


def test_routes_constant_matches_turn_route_enum():
    assert ROUTES == {r.value for r in TurnRoute}  # golden.py 手工复制的集合漂了就红


async def test_report_carries_top_hits_for_rank_autopsy():
    rep = await run_golden(make(HITS, enable_rerank=False), ITEMS[:1], k=2)
    hits = rep.items[0].hits
    assert [h["rank"] for h in hits] == [1, 2] and [h["id"] for h in hits] == ["a", "b"]  # 只带被评判的前 k 个
    assert hits[0]["doc_id"] == "d-a" and hits[0]["head"] == "c-a" and hits[0]["score"] > 0  # 分数是融合后的分，不是路分
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)  # 按名次单调
    assert json.loads(rep.to_json())["items"][0]["hits"][1]["id"] == "b"  # 序列化后仍在
    failed = await run_golden(make(vec_error=RuntimeError("v"), fts_error=RuntimeError("f")), ITEMS[:1], k=3)
    assert failed.items[0].hits == ()  # 没拿到检索结果就没有 hits
