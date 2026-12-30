"""9.5 B 片单测：IdfFtsSearch 的池内重排 / 降级回退 / build_fts 开关 / HybridRetriever 探测。不连库。"""

import asyncio
import math
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace

from app.core.config.settings import RetrievalConfig, Settings
from app.core.rag.df_stats import DfStats, DfStatsUnavailable
from app.core.rag.retriever import HybridRetriever, IdfFtsSearch, PGFtsSearch, build_fts
from app.core.rag.retriever import fts_idf as mod

T = "t1"


def hit(i, text, score=1.0):
    return SimpleNamespace(id=f"c{i}", score=score, metadata={"content": text})


def stats(ndf, ndoc, calls=None):
    async def _load(tenant):
        if calls is not None:
            calls.append(tenant)
        return DfStats(ndf=dict(ndf), ndoc=ndoc, stale=False)

    return _load


def stub_pool(monkeypatch, hits, seen=None):
    """替身：PGFtsSearch.search 直接返回给定池（不动 IdfFtsSearch 自己的 search）。"""

    async def _search(self, query, k, kb_ids):
        if seen is not None:
            seen.append((query, k, list(kb_ids)))
        return list(hits)

    monkeypatch.setattr(mod.PGFtsSearch, "search", _search)


def make(loader):
    return IdfFtsSearch(lambda: None, lang_config="simple", segmenter=False, tenant_id=T, stats=loader)


def test_rerank_promotes_rare_term_and_pool_is_k5(monkeypatch):
    # 池序（ts_rank_cd）把出现 3 次「苹果」的 c2 放前面；idf 把含稀有词「香蕉」的 c1 提前
    h1, h2 = hit(1, "苹果 香蕉"), hit(2, "苹果 苹果 苹果")
    seen = []
    stub_pool(monkeypatch, [h2, h1], seen)
    deg = []
    out = asyncio.run(make(stats({"苹果": 10, "香蕉": 1}, 100)).search("苹果 香蕉", 2, ["kb"], deg))
    assert [h.id for h in out] == ["c1", "c2"]
    assert deg == []  # 有统计、正常打分：不记降级
    assert seen == [("苹果 香蕉", 10, ["kb"])]  # 池 = k·5
    assert out[0].score == 1.0  # SearchHit.score 保持原值，只换顺序


def test_lowercase_both_sides(monkeypatch):
    # 查询里是 GPU、正文里是 gpu，df 的键是小写。不 lower 的话 c('gpu') = 0，c1 得 0 分而落败
    h1, h2 = hit(1, "gpu"), hit(2, "显存 显存 显存")
    stub_pool(monkeypatch, [h2, h1])
    out = asyncio.run(make(stats({"gpu": 1, "显存": 100, "显": 100, "存": 100}, 200)).search("GPU 显存", 2, ["kb"], []))
    assert [h.id for h in out] == ["c1", "c2"]


def test_df_zero_is_smoothed_and_not_degraded(monkeypatch):
    h = hit(1, "苹果")
    stub_pool(monkeypatch, [h])
    deg = []
    out = asyncio.run(make(stats({}, 50)).search("苹果", 1, ["kb"], deg))
    assert [x.id for x in out] == ["c1"] and deg == []


def test_unavailable_falls_back_to_pool_order(monkeypatch):
    hits = [hit(1, "x"), hit(2, "x"), hit(3, "x")]
    stub_pool(monkeypatch, hits)

    async def boom(tenant):
        raise DfStatsUnavailable("no stats")

    deg = []
    out = asyncio.run(make(boom).search("苹果", 2, ["kb"], deg))
    assert [x.id for x in out] == ["c1", "c2"]  # 池序前 k
    assert deg == ["fts_idf_unavailable: DfStatsUnavailable: no stats"]


def test_other_error_falls_back(monkeypatch):
    hits = [hit(1, "x"), hit(2, "y")]
    stub_pool(monkeypatch, hits)

    async def boom(tenant):
        raise RuntimeError("boom")

    deg = []
    out = asyncio.run(make(boom).search("苹果", 1, ["kb"], deg))
    assert [x.id for x in out] == ["c1"]
    assert deg == ["fts_idf_failed: RuntimeError: boom"]


def test_ndoc_zero_is_unavailable(monkeypatch):
    hits = [hit(1, "x"), hit(2, "y")]
    stub_pool(monkeypatch, hits)
    deg = []
    out = asyncio.run(make(stats({"苹果": 1}, 0)).search("苹果", 2, ["kb"], deg))
    assert [x.id for x in out] == ["c1", "c2"]
    assert deg == ["fts_idf_unavailable: ndoc=0"]


def test_empty_pool_returns_empty_and_skips_stats(monkeypatch):
    calls = []
    stub_pool(monkeypatch, [])
    deg = []
    out = asyncio.run(make(stats({}, 10, calls)).search("苹果", 3, ["kb"], deg))
    assert out == [] and calls == [] and deg == []


def test_degraded_none_is_tolerated(monkeypatch):
    hits = [hit(1, "x"), hit(2, "y")]
    stub_pool(monkeypatch, hits)

    async def boom(tenant):
        raise DfStatsUnavailable("no stats")

    out = asyncio.run(make(boom).search("苹果", 1, ["kb"]))
    assert [x.id for x in out] == ["c1"]


def test_tie_keeps_pool_order(monkeypatch):
    # 正文里一个查询词都没有（全零分）：稳定排序保持池序，不退化成按 id 乱序
    hits = [hit(3, "别的"), hit(1, "其他"), hit(2, "无关")]
    stub_pool(monkeypatch, hits)
    out = asyncio.run(make(stats({"苹果": 1}, 10)).search("苹果", 3, ["kb"], []))
    assert [x.id for x in out] == ["c3", "c1", "c2"]


def test_header_tokens_count_like_df(monkeypatch):
    # §9.6：df 的键来自 tsv = header_seg + content_seg（标题词计入 df）；打分侧同样数标题。
    # 两块正文都没有查询词；c1 的标题有、c2 没有。只数正文时两块全 0 分、保持池序（c2 在前）
    h1 = SimpleNamespace(id="c1", score=1.0, metadata={"content": "无关", "header_path": "年假 申请"})
    h2 = SimpleNamespace(id="c2", score=1.0, metadata={"content": "无关"})
    stub_pool(monkeypatch, [h2, h1])
    out = asyncio.run(make(stats({"年假": 1, "申请": 1}, 100)).search("年假 申请", 2, ["kb"], []))
    assert [h.id for h in out] == ["c1", "c2"]
    assert out[0].score == 1.0  # SearchHit.score 仍是原值

def test_stats_called_with_explicit_tenant(monkeypatch):
    calls = []
    stub_pool(monkeypatch, [hit(1, "苹果")])
    asyncio.run(make(stats({"苹果": 1}, 10, calls)).search("苹果", 1, ["kb"], []))
    assert calls == [T]


def test_pool_limit_in_sql_is_k5():
    # 真走父类的 SQL 路径：LIMIT 绑定值应为 k·5
    calls = []

    class Sess:
        async def execute(self, stmt, params=None):
            calls.append((str(stmt), dict(params or {})))
            return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: []))

    @asynccontextmanager
    async def scope():
        yield Sess()

    s = IdfFtsSearch(lambda: scope(), lang_config="simple", segmenter=False, tenant_id=T, stats=stats({}, 10))
    out = asyncio.run(s.search("苹果", 5, ["kb"], []))
    assert out == [] and calls
    limits = [params[m.group(1)] for stmt, params in calls for m in [re.search(r"LIMIT\s+:(\w+)", stmt)] if m]
    assert limits == [25]


def test_build_fts_switch(monkeypatch):
    off = build_fts(T, lambda: None, cfg=RetrievalConfig(fts_idf=False))
    assert type(off) is PGFtsSearch  # 显式关：与原来的 PGFtsSearch(...) 一致
    off2 = build_fts(T, lambda: None, cfg=RetrievalConfig(fts_idf=True, fts_segmenter="none"))
    assert type(off2) is PGFtsSearch  # 分词器不是 jieba：不开
    on = build_fts(T, lambda: None, cfg=RetrievalConfig(fts_idf=True))
    assert type(on) is IdfFtsSearch and on._tenant_id == T and on._stats is mod.get_stats
    assert type(build_fts(T, cfg=RetrievalConfig(fts_idf=False))) is PGFtsSearch  # 显式关：不传作用域也能装配（关着时不碰库）
    assert type(build_fts(T, cfg=RetrievalConfig())) is IdfFtsSearch  # 默认开：不传作用域也能装配（构造期不碰库，首查询才取 df）
    monkeypatch.setattr(mod, "get_settings", lambda: SimpleNamespace(retrieval=RetrievalConfig(fts_idf=True)))
    assert type(build_fts(T, lambda: None)) is IdfFtsSearch  # 不传 cfg：走 get_settings()


def test_settings_field_is_registered():
    assert RetrievalConfig().fts_idf is True
    # pydantic extra='ignore'：默认开（2026-12-30）；字段没进模型时这里是 False 或 AttributeError，都不等于 True
    assert Settings(retrieval={"fts_idf": True}).retrieval.fts_idf is True
    assert Settings(retrieval={"fts_idf": False}).retrieval.fts_idf is False  # 关的入口仍在


def test_hybrid_dispatches_on_probe():
    class OldFts:
        def __init__(self):
            self.calls = []

        async def search(self, query, k, kb_ids):
            self.calls.append((query, k, list(kb_ids)))
            return []

    old = OldFts()
    r = HybridRetriever(None, None, old, reranker=None, gpu=None)
    assert r._fts_takes_degraded is False
    asyncio.run(r._search_fts("q", 3, ["kb"], ["x"]))
    assert old.calls == [("q", 3, ["kb"])]  # 老实现：不传 degraded

    class NewFts(OldFts):
        async def search(self, query, k, kb_ids, degraded=None):
            self.calls.append((query, k, list(kb_ids), list(degraded or [])))
            return []

    new = NewFts()
    r2 = HybridRetriever(None, None, new, reranker=None, gpu=None)
    assert r2._fts_takes_degraded is True
    asyncio.run(r2._search_fts("q", 3, ["kb"], ["x"]))
    assert new.calls == [("q", 3, ["kb"], ["x"])]
