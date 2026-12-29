"""checkpoint 保留期清扫：cutoff、上限与保留期透传、没拿到锁不扫、空列表不连库、循环异常不停。SQL 在 tests/db。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.core.services import checkpoint_cleanup as mod

class _Lock:
    def __init__(self, ok: bool) -> None:
        self.ok, self.released = ok, 0

    async def acquire(self) -> bool:
        return self.ok

    async def release(self) -> None:
        self.released += 1

def _patch(monkeypatch, threads) -> dict:
    seen = {"scan": 0, "retention": None, "limit": None, "purged": []}

    async def scan(*, retention=None, now=None, limit=mod.BATCH):
        seen["scan"] += 1; seen["retention"] = retention; seen["limit"] = limit
        return threads

    async def purge(ids):
        seen["purged"].append(list(ids)); return 3 * len(ids)

    monkeypatch.setattr(mod, "scan_stale", scan)
    monkeypatch.setattr(mod, "purge_threads", purge)
    return seen

def test_cutoff_is_now_minus_retention():
    now = datetime(2026, 12, 29, tzinfo=timezone.utc)
    assert mod.cutoff(timedelta(days=7), now) == now - timedelta(days=7)

def test_run_once_skips_scan_when_lock_held(monkeypatch):
    seen = _patch(monkeypatch, ["t:s:a"])
    lock = _Lock(ok=False)
    assert asyncio.run(mod.run_once(lock=lock)) == 0
    assert seen["scan"] == 0 and seen["purged"] == [] and lock.released == 0

def test_run_once_purges_what_scan_found(monkeypatch):
    threads = [f"t:s:{i}" for i in range(150)]                      # 超过 BATCH 也照单删：上限由扫描负责
    seen = _patch(monkeypatch, threads)
    lock = _Lock(ok=True)
    assert asyncio.run(mod.run_once(lock=lock)) == 150
    assert seen["purged"] == [threads] and lock.released == 1

def test_run_once_passes_retention_and_limit(monkeypatch):
    seen = _patch(monkeypatch, [])
    asyncio.run(mod.run_once(retention=timedelta(days=1), limit=7))
    assert seen["limit"] == 7 and seen["retention"] == timedelta(days=1)

def test_purge_threads_empty_is_noop(monkeypatch):
    def _boom(*a, **kw):
        raise AssertionError("空列表不该连库")
    monkeypatch.setattr(mod, "create_async_engine", _boom)
    assert asyncio.run(mod.purge_threads([])) == 0

def test_loop_survives_failures(monkeypatch):
    calls = {"n": 0}

    async def failing(*, lock=None, limit=mod.BATCH, retention=None):
        calls["n"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "run_once", failing)

    async def scenario():
        task = asyncio.create_task(mod.checkpoint_cleanup_loop(interval=0.01))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls["n"] >= 2

    asyncio.run(scenario())
