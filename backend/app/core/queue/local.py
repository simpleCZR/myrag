"""进程内队列（单机档）。api 与 worker 必须在同进程（lifespan 里起 worker 任务）才可用。

跨进程不可见：换成独立 worker 进程或多副本时必须用 RedisQueue，
否则任务放进去却永远没人消费。
"""
from __future__ import annotations

import asyncio

from app.core.queue.base import IndexJob, QueueClosed, QueueFull


class LocalQueue:
    def __init__(self, maxsize: int = 1000) -> None:
        self._q: asyncio.Queue[IndexJob] = asyncio.Queue(maxsize=maxsize)
        self._closed = False

    async def enqueue(self, job: IndexJob) -> None:
        if self._closed:
            raise QueueClosed("queue is closed")
        try:
            self._q.put_nowait(job)                     # 不等待：背压立刻反馈给上传接口
        except asyncio.QueueFull as e:
            raise QueueFull(f"queue is full (maxsize={self._q.maxsize})") from e

    async def get(self) -> IndexJob:
        if self._closed and self._q.empty():
            raise QueueClosed("queue is closed and drained")
        return await self._q.get()

    async def size(self) -> int:
        return self._q.qsize()

    async def close(self) -> None:
        self._closed = True
