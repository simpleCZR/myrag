"""进程内队列：关闭要能唤醒阻塞中的消费者，已入队的任务仍要处理完，关闭后拒绝入队。"""
import asyncio
import uuid

import pytest

from app.core.queue.base import IndexJob, QueueClosed
from app.core.queue.local import LocalQueue

async def test_close_wakes_blocked_getter():
    """worker 空闲时阻塞在 get() 上：close() 必须立刻唤醒它，而不是等关闭超时。"""
    q = LocalQueue()
    getter = asyncio.create_task(q.get())
    await asyncio.sleep(0)                               # 让它真的阻塞在 get 上
    await q.close()
    with pytest.raises(QueueClosed):
        await asyncio.wait_for(getter, timeout=1)       # 修之前这里会超时

async def test_close_drains_pending_jobs_first():
    q = LocalQueue()
    job = IndexJob(tenant_id="t1", doc_id=str(uuid.uuid4()))
    await q.enqueue(job)
    await q.close()
    assert (await q.get()) == job                        # 关闭前入队的仍要处理完
    with pytest.raises(QueueClosed):
        await q.get()
    with pytest.raises(QueueClosed):
        await q.enqueue(job)                             # 关闭后一律拒绝入队
