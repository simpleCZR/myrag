"""审批超时按拒绝（9-3）：cutoff、批量上限、锁、单轮失败不停、循环不停。扫描 SQL 在 tests/db，端到端在 e2e。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.core.services import approval_timeout as mod


class _Lock:
    def __init__(self, ok: bool) -> None:
        self.ok, self.released = ok, 0

    async def acquire(self) -> bool:
        return self.ok

    async def release(self) -> None:
        self.released += 1


def _patch(monkeypatch, turns, fail_first: bool = False) -> dict:
    seen: dict = {"scanned": 0, "limit": None, "expired": [], "fail": fail_first}

    async def scan(*, limit, **kw):
        seen["scanned"] += 1
        seen["limit"] = limit
        return turns

    async def expire(turn):
        if seen["fail"]:
            seen["fail"] = False
            raise RuntimeError("boom")
        seen["expired"].append(turn.turn_id)
        return True

    monkeypatch.setattr(mod, "scan_expired", scan)
    monkeypatch.setattr(mod, "expire_one", expire)
    return seen


def test_cutoff_is_now_minus_timeout():
    now = datetime(2026, 12, 30, tzinfo=timezone.utc)
    assert mod.cutoff(timedelta(seconds=300), now) == now - timedelta(seconds=300)


def test_run_once_skips_scan_when_lock_held(monkeypatch):
    seen = _patch(monkeypatch, [mod.ExpiredTurn("t", "a", "s", "member")])
    lock = _Lock(ok=False)
    assert asyncio.run(mod.run_once(lock=lock)) == 0
    assert seen["scanned"] == 0 and lock.released == 0    # 没拿到锁不进 try/finally，不 release（与 reconcile_loop 一致；RedisLock 失败时 release 也不会误删别人的锁）


def test_run_once_expires_each_and_counts(monkeypatch):
    turns = [mod.ExpiredTurn("t", "a", "s", "member"), mod.ExpiredTurn("t", "b", "s", "member")]
    seen = _patch(monkeypatch, turns)
    lock = _Lock(ok=True)
    assert asyncio.run(mod.run_once(lock=lock, limit=7)) == 2
    assert seen["expired"] == ["a", "b"] and seen["limit"] == 7 and lock.released == 1


def test_run_once_keeps_going_after_one_failure(monkeypatch):
    turns = [mod.ExpiredTurn("t", "a", "s", "member"), mod.ExpiredTurn("t", "b", "s", "member")]
    seen = _patch(monkeypatch, turns, fail_first=True)
    assert asyncio.run(mod.run_once()) == 1
    assert seen["expired"] == ["b"]


def test_loop_survives_failures(monkeypatch):
    calls = {"n": 0}

    async def failing(*, lock=None, limit=mod.BATCH):
        calls["n"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "run_once", failing)

    async def scenario():
        task = asyncio.create_task(mod.approval_timeout_loop(interval=0.01))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls["n"] >= 2

    asyncio.run(scenario())
