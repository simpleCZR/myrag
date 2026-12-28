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
        self._closed = asyncio.Event()

    async def enqueue(self, job: IndexJob) -> None:
        if self._closed.is_set():
            raise QueueClosed("queue is closed")
        try:
            self._q.put_nowait(job)                     # 不等待：背压立刻反馈给上传接口
        except asyncio.QueueFull as e:
            raise QueueFull(f"queue is full (maxsize={self._q.maxsize})") from e

    async def get(self) -> IndexJob:
        """无任务时等待，不轮询。close() 会唤醒正在等待的消费者：队列取空即抛 QueueClosed。"""
        if self._closed.is_set() and self._q.empty():
            raise QueueClosed("queue is closed and drained")
        getter = asyncio.ensure_future(self._q.get())
        woken = asyncio.ensure_future(self._closed.wait())
        try:
            await asyncio.wait({getter, woken}, return_when=asyncio.FIRST_COMPLETED)
            if getter.done():
                return getter.result()                  # 任务和关闭同时到：先交任务，已入队的要处理完
            raise QueueClosed("queue is closed and drained")  # 被关闭唤醒且没拿到：关闭后不会再有入队
        finally:
            for fut in (getter, woken):
                if not fut.done():
                    fut.cancel()

    async def size(self) -> int:
        return self._q.qsize()

    async def close(self) -> None:
        self._closed.set()                              # 唤醒所有阻塞在 get() 上的消费者