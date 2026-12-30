"""9.5 B 片端到端（需要 PG，且已迁移到 head）：真 chunks + 真 fts_df_stats + IdfFtsSearch 重排。

造数复用 test_pg_chunk_sync 的 helper（与 test_df_stats 同一套，只动租户 T）；夹具与清理由 test_df_stats 复用。
统计缺失的回退路径在单测里覆盖（库里无行时 get_stats 会同步算一次，造不出 Unavailable）。
"""

import math
from collections import Counter

import pytest
from sqlalchemy import text

from app.core.config.settings import RetrievalConfig
from app.core.db.engine import dispose_engine, init_engine, session_scope
from app.core.rag import df_stats
from app.core.rag.pg_sync_backend import PgChunkSyncBackend
from app.core.rag.retriever import IdfFtsSearch, PGFtsSearch, build_fts
from app.core.rag.segment import segment
from tests.db.test_df_stats import _clear_stats, _settle
from tests.db.test_pg_chunk_sync import T, _drop_doc, _make_doc, _write

async def _kb_ids(doc) -> list[str]:
    """_make_doc 只返回文档 id；kb 是它随手建的真实 UUID（documents.kb_id 列）。_write 写进 metadata 的 "kb1" 只是 JSON 字段，不参与 SQL 过滤。"""
    async with session_scope(T) as s:
        kb = (await s.execute(text("select kb_id from documents where id = :d"), {"d": doc})).scalar()
    return [str(kb)]
ON = RetrievalConfig(fts_idf=True, fts_lang_config="simple", fts_segmenter="jieba")
OFF = RetrievalConfig(fts_idf=False)  # 默认已开（2026-12-30），显式关


@pytest.fixture
async def engine():
    init_engine()
    await _clear_stats()  # 统计行不随外键级联，进出都清
    yield
    await dispose_engine()


CONTENTS = ["显卡配置说明显卡 显卡", "显卡配置说明 电源功率", "显卡配置说明"]  # 「显卡」常见、「电源功率」只在第 2 块
QUERY = "显卡 电源功率"


def _expected_order(st) -> list[str]:
    """用真统计手算 idf 顺序（公式同 fts_idf.py；并列保持给定顺序，即稳定排序）。"""
    toks = {t.lower() for t in segment(QUERY) if t}

    def score(content: str) -> float:
        c = Counter(t.lower() for t in segment(content) if t)
        return sum(
            math.log(1 + (st.ndoc - st.ndf.get(t, 0) + 0.5) / (st.ndf.get(t, 0) + 0.5)) * c[t] / (c[t] + 1)
            for t in toks
            if c[t]
        )

    ranked = sorted(((score(c), i, c) for i, c in enumerate(CONTENTS)), key=lambda x: (-x[0], x[1]))
    assert len({round(s, 9) for s, _, _ in ranked}) == len(CONTENTS)  # 分数互不相同，顺序无歧义
    return [c for _, _, c in ranked]


async def test_idf_reranks_real_pool_with_real_stats(engine):
    doc = await _make_doc()
    try:
        await PgChunkSyncBackend(T).apply([_write(doc, i, c) for i, c in enumerate(CONTENTS)], [])
        await df_stats.refresh(T)
        st = await df_stats.get_stats(T)
        assert st.stale is False and st.ndoc == len(CONTENTS)
        fts = build_fts(T, lambda: session_scope(T), cfg=ON)
        assert isinstance(fts, IdfFtsSearch)
        deg: list[str] = []
        hits = await fts.search(QUERY, 3, await _kb_ids(doc), deg)
        assert [h.metadata["content"] for h in hits] == _expected_order(st)
        assert deg == []  # 有统计、正常打分：不记降级
        assert [h.metadata["content"] for h in hits] != CONTENTS  # 池序（ts_rank_cd）被 idf 改写
    finally:
        await _drop_doc(doc)
        await _clear_stats()


async def test_switch_off_is_plain_pgfts_and_stale_stats_still_rerank(engine):
    doc = await _make_doc()
    try:
        await PgChunkSyncBackend(T).apply([_write(doc, i, c) for i, c in enumerate(CONTENTS)], [])
        await df_stats.refresh(T)
        base = [h.metadata["content"] for h in await PGFtsSearch(lambda: session_scope(T)).search(QUERY, 3, await _kb_ids(doc))]
        off = build_fts(T, lambda: session_scope(T), cfg=OFF)
        assert type(off) is PGFtsSearch  # 显式关：还是原来的读路径
        assert [h.metadata["content"] for h in await off.search(QUERY, 3, await _kb_ids(doc))] == base
        await df_stats.mark_stale(T)  # stale：先拿旧值重排，不算降级（§6）
        deg: list[str] = []
        hits = await build_fts(T, lambda: session_scope(T), cfg=ON).search(QUERY, 3, await _kb_ids(doc), deg)
        assert [h.metadata["content"] for h in hits] == _expected_order(await df_stats.get_stats(T))
        assert deg == []
        await _settle(T)
        assert (await df_stats.get_stats(T)).stale is False
    finally:
        await _drop_doc(doc)
        await _settle(T)
        await _clear_stats()


async def test_title_only_match_is_scored_not_sunk(engine):
    # §9.6：df 的键含标题词，打分侧也数标题。第 1 块「申请」只在标题里、第 0 块在正文里：
    # 只数正文时第 1 块 0 分被沉底；数标题后两块并列（c=1）保持池序（ts_rank_cd 标题 A 权重 → 第 1 块在前）。
    doc = await _make_doc()
    try:
        writes = [_write(doc, 0, "申请 流程"), _write(doc, 1, "显卡 其他")]
        assert isinstance(writes[1].metadata, dict)
        writes[1].metadata["header_path"] = "申请"
        await PgChunkSyncBackend(T).apply(writes, [])
        await df_stats.refresh(T)
        st = await df_stats.get_stats(T)
        assert st.ndoc == 2 and st.ndf.get("申请") == 2 and st.ndf.get("流程") == 1  # df 把标题词也算上了
        hits = await build_fts(T, lambda: session_scope(T), cfg=ON).search("申请", 2, await _kb_ids(doc), [])
        assert [h.metadata["content"] for h in hits] == ["显卡 其他", "申请 流程"]
        assert hits[0].metadata["header_path"] == "申请"
    finally:
        await _drop_doc(doc)
        await _clear_stats()