"""trace 清理（红线 24 第四个跨租户例外）：purge_traces 发固定 DELETE 只碰 traces、按 trace_retention_days 截断；run_once 调它且失败不影响对账结果。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import postgresql

from app.core.queue import reconcile_loop
from app.core.services import recycle


class _Conn:
    def __init__(self) -> None:
        self.sql = ""
        self.params: dict = {}

    async def execute(self, stmt):
        compiled = stmt.compile(dialect=postgresql.dialect())
        self.sql, self.params = str(compiled), dict(compiled.params)
        return SimpleNamespace(rowcount=3)


class _Begin:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *exc):
        return False


class _Engine:
    def __init__(self) -> None:
        self.conn = _Conn()
        self.disposed = False

    def begin(self):
        return _Begin(self.conn)

    async def dispose(self):
        self.disposed = True


def _settings(url):
    return SimpleNamespace(trace_retention_days=30, database=SimpleNamespace(migration_url=url))


def test_purge_traces_fixed_delete_only_traces(monkeypatch):
    engine, urls = _Engine(), []
    monkeypatch.setattr(recycle, "get_settings", lambda: _settings("postgresql+asyncpg://x"))
    monkeypatch.setattr(recycle, "create_async_engine", lambda url: urls.append(url) or engine)
    now = datetime(2026, 12, 30, tzinfo=timezone.utc)
    removed = asyncio.run(recycle.purge_traces(now=now))
    assert removed == 3 and urls == ["postgresql+asyncpg://x"] and engine.disposed
    assert engine.conn.sql.startswith("DELETE FROM traces WHERE traces.created_at <")   # 固定语句，只碰 traces
    assert list(engine.conn.params.values()) == [now - timedelta(days=30)]              # 唯一绑定值 = 30 天前


def test_purge_traces_no_url_raises(monkeypatch):
    monkeypatch.setattr(recycle, "get_settings", lambda: _settings(None))
    with pytest.raises(RuntimeError):
        asyncio.run(recycle.purge_traces())


def _wire(monkeypatch, purge_traces):
    async def requeue(**kw):
        return "REPORT"
    async def purge_expired():
        return 0
    monkeypatch.setattr(reconcile_loop, "requeue_stuck", requeue)
    monkeypatch.setattr(reconcile_loop, "purge_expired", purge_expired)
    monkeypatch.setattr(reconcile_loop, "purge_traces", purge_traces)


def test_run_once_purges_recycle_then_traces(monkeypatch):
    calls = []
    async def purge_expired():
        calls.append("recycle")
    async def purge_traces():
        calls.append("traces")
    async def requeue(**kw):
        return "REPORT"
    monkeypatch.setattr(reconcile_loop, "requeue_stuck", requeue)
    monkeypatch.setattr(reconcile_loop, "purge_expired", purge_expired)
    monkeypatch.setattr(reconcile_loop, "purge_traces", purge_traces)
    out = asyncio.run(reconcile_loop.run_once(SimpleNamespace(enqueue=None), older_than=timedelta(minutes=5)))
    assert out == "REPORT" and calls == ["recycle", "traces"]


def test_trace_purge_failure_keeps_report(monkeypatch):
    async def purge_traces():
        raise RuntimeError("没配 migration_url")
    _wire(monkeypatch, purge_traces)
    out = asyncio.run(reconcile_loop.run_once(SimpleNamespace(enqueue=None), older_than=timedelta(minutes=5)))
    assert out == "REPORT"


def test_trace_purge_unexpected_error_keeps_report(monkeypatch):
    async def purge_traces():
        raise ValueError("boom")
    _wire(monkeypatch, purge_traces)
    out = asyncio.run(reconcile_loop.run_once(SimpleNamespace(enqueue=None), older_than=timedelta(minutes=5)))
    assert out == "REPORT"
