"""fts_df_stats 端到端（需要 PG，且已迁移到 head）：写子块 → refresh → ndf 与手算一致；标 stale → 旧值 + 后台刷；别的租户读不到。
造数复用 test_pg_chunk_sync 的 helper（PgChunkSyncBackend 走 ORM 事件，content_seg / tsv 自动生成，与生产同路径）。"""
import asyncio

import pytest
from sqlalchemy import text

from app.core.db.engine import dispose_engine, init_engine, session_scope
from app.core.rag import df_stats
from app.core.rag.pg_sync_backend import PgChunkSyncBackend
from app.core.rag.segment import segment
from tests.db.test_pg_chunk_sync import T, _drop_doc, _make_doc, _write


@pytest.fixture
async def engine():
    init_engine()
    await _clear_stats()                                 # 统计行不随外键级联，进出都清
    yield
    await dispose_engine()


async def _settle(tenant: str) -> None:
    for _ in range(100):
        if tenant not in df_stats._inflight:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("后台刷新未结束")


async def _clear_stats() -> None:
    async with session_scope(T) as s:
        await s.execute(text("delete from fts_df_stats where tenant_id = :t"), {"t": T})


async def test_refresh_counts_child_chunks_and_stale_serves_old(engine):
    doc = await _make_doc()
    try:
        base, _ = await df_stats.refresh(T)              # 基线：T 下已有的子块数（应为 0）
        await PgChunkSyncBackend(T).apply([_write(doc, 0, "显卡配置说明"), _write(doc, 1, "电源功率")], [])
        await _clear_stats()
        st = await df_stats.get_stats(T)                # 无行 → 同步算一次
        assert st.stale is False and st.ndoc == base + 2
        for tok in {*segment("显卡配置说明"), *segment("电源功率")}:
            assert st.ndf[tok.lower()] == 1               # 'simple' 配置把词元小写化
        assert "显卡功率" not in st.ndf                    # 跨块拼接的词不存在——df 是词元级计数

        await df_stats.mark_stale(T)
        old = await df_stats.get_stats(T)                # stale：先拿旧值，后台刷一次
        assert old.stale is True and old.ndoc == base + 2
        await _settle(T)
        assert (await df_stats.get_stats(T)).stale is False

        await _drop_doc(doc)                             # 子块随外键级联删；标 stale 后刷新 → 归零
        await df_stats.mark_stale(T)
        assert (await df_stats.refresh(T))[0] == base
    finally:
        await _drop_doc(doc)
        await _clear_stats()


async def test_other_tenant_cannot_see_stats_row(engine):
    try:
        await df_stats.refresh(T)
        async with session_scope("t_other") as s:
            n = (await s.execute(text("select count(*) from fts_df_stats where tenant_id = :t"), {"t": T})).scalar()
        assert n == 0                                    # RLS 过滤，别的租户读不到
    finally:
        await _clear_stats()
