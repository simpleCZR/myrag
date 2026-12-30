"""df_stats 纯单元（不连库）：会话层全部 monkeypatch。mark_stale 永不抛；stale 读只排一个后台刷新；无统计且算失败 → DfStatsUnavailable。"""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.core.rag import df_stats
from app.core.rag.df_stats import DfStats, DfStatsUnavailable


class _Session:
    def __init__(self) -> None:
        self.calls: list = []

    async def execute(self, stmt, params=None):   # noqa: ANN001 —— 测试替身
        self.calls.append((str(stmt), params))


class _Boom(Exception):
    pass


def _ret(value):
    async def _f(_tenant_id):
        return value
    return _f


async def test_mark_stale_writes_flag_and_never_raises(monkeypatch, caplog):
    sess = _Session()

    @asynccontextmanager
    async def ok(tenant_id=None):
        yield sess

    @asynccontextmanager
    async def down(tenant_id=None):
        raise _Boom("db down")
        yield  # pragma: no cover

    monkeypatch.setattr(df_stats, "session_scope", ok)
    await df_stats.mark_stale("t1")
    assert sess.calls[0][1] == {"t": "t1"} and "stale = true" in sess.calls[0][0]

    monkeypatch.setattr(df_stats, "session_scope", down)
    with caplog.at_level("WARNING"):
        await df_stats.mark_stale("t1")            # 不抛：入库 / 删除主流程不受影响
    assert any("mark_stale failed" in r.getMessage() for r in caplog.records)


async def test_get_stats_stale_serves_old_and_schedules_one_refresh(monkeypatch):
    calls: list = []

    async def fake_refresh(t):
        calls.append(t)
        return 3, 1

    async def fake_row(t):
        return SimpleNamespace(df={"gpu": 2}, ndoc_total=3, stale=True)

    monkeypatch.setattr(df_stats, "refresh", fake_refresh)
    monkeypatch.setattr(df_stats, "_row", fake_row)
    a = await df_stats.get_stats("t1")           # 两次读只排一个后台任务，都拿旧值
    b = await df_stats.get_stats("t1")
    assert a == b == DfStats({"gpu": 2}, 3, True)
    for _ in range(20):
        await asyncio.sleep(0)
    assert calls == ["t1"] and df_stats._inflight == set()


async def test_get_stats_without_row_computes_or_raises(monkeypatch):
    async def fake_refresh_fail(t):
        raise _Boom("ts_stat failed")

    async def fake_refresh_ok(t):
        return 3, 1

    monkeypatch.setattr(df_stats, "_row", _ret(None))
    monkeypatch.setattr(df_stats, "refresh", fake_refresh_fail)
    with pytest.raises(DfStatsUnavailable, match="ts_stat failed"):
        await df_stats.get_stats("t1")

    monkeypatch.setattr(df_stats, "refresh", fake_refresh_ok)
    monkeypatch.setattr(df_stats, "_row", _ret(SimpleNamespace(df={"gpu": "2"}, ndoc_total=3, stale=False)))
    assert await df_stats.get_stats("t1") == DfStats({"gpu": 2}, 3, False)   # 字符串计数也归一成 int


def test_ts_stat_query_escapes_quotes():
    assert "tenant_id = 'o''neil' and kind = 'child'" in df_stats._ts_stat_query("o'neil")
