"""定时对账：只收停在中间状态的文档；拿到锁才跑；循环被取消或队列关闭时退出。"""
import asyncio
from datetime import timedelta

import pytest

import app.core.queue.reconcile_loop as loop
from app.core.db.models import DocStatus
from app.core.queue.base import QueueClosed
from app.core.queue.local import LocalQueue
from app.core.services.reconcile import REPLAYABLE


class Lock:
    def __init__(self, free: bool = True) -> None:
        self.free, self.released = free, 0

    async def acquire(self) -> bool:
        ok, self.free = self.free, False
        return ok

    async def release(self) -> None:
        self.released += 1
        self.free = True


async def test_run_once_passes_states_and_window_and_releases_lock(monkeypatch):
    seen = {}

    async def fake(**kw):
        seen.update(kw)
        return "report"

    monkeypatch.setattr(loop, "requeue_stuck", fake)
    q, lock = LocalQueue(), Lock()
    window = timedelta(minutes=30)
    assert await loop.run_once(q, older_than=window, lock=lock) == "report"
    assert seen["states"] == loop.STUCK_STATES and seen["older_than"] == window
    assert seen["enqueue"].__self__ is q                 # 入队走的是传进来的这个队列
    assert lock.released == 1


def test_stuck_states_exclude_partial():
    assert DocStatus.partial not in loop.STUCK_STATES          # partial 是常态，定时重放会无限重跑
    assert set(loop.STUCK_STATES) < set(REPLAYABLE)            # 且是启动对账那组状态的子集


async def test_run_once_skips_when_lock_is_held(monkeypatch):
    async def must_not_run(**kw):
        raise AssertionError("没拿到锁不该扫描")

    monkeypatch.setattr(loop, "requeue_stuck", must_not_run)
    lock = Lock(free=False)
    assert await loop.run_once(LocalQueue(), older_than=timedelta(0), lock=lock) is None
    assert lock.released == 0                                  # 没拿到的锁不能去释放


async def test_loop_runs_repeatedly_and_stops_when_cancelled(monkeypatch):
    calls = []

    async def fake(**kw):
        calls.append(1)

    monkeypatch.setattr(loop, "requeue_stuck", fake)
    monkeypatch.setattr(loop, "purge_traces", lambda: asyncio.sleep(0))  # 节奏测试不连真库：purge_traces 也替身掉
    monkeypatch.setattr(loop, "purge_expired", lambda: asyncio.sleep(0))  # 同上，节奏测试不碰回收站清理
    t = asyncio.create_task(loop.reconcile_loop(LocalQueue(), interval=0.01, older_than=timedelta(0)))
    for _ in range(300):                         # 最多等 3s；按条件而不是固定墙钟：Windows 定时器粒度 + 负载会拖长 sleep
        if len(calls) >= 2:
            break
        await asyncio.sleep(0.01)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert len(calls) >= 2


async def test_loop_stops_when_queue_is_closed(monkeypatch):
    async def closed(**kw):
        raise QueueClosed

    monkeypatch.setattr(loop, "requeue_stuck", closed)
    q = LocalQueue()
    await q.close()
    await asyncio.wait_for(                       # 正常返回，不是超时，也不是异常
        loop.reconcile_loop(q, interval=0.01, older_than=timedelta(0)), timeout=2)
