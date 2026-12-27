"""M08 队列与 worker（M14）：有界背压、先进先出、关闭语义、工厂选择、worker 顺序消费与容错。"""
from types import SimpleNamespace
import pytest
from app.core.queue.redis import RedisQueue
from app.core.queue import IndexJob, LocalQueue, QueueClosed, QueueFull, get_queue, reset_queue
from app.core.queue.worker import IndexWorker


def job(n: int) -> IndexJob:
    return IndexJob(tenant_id="t1", doc_id=f"00000000-0000-0000-0000-{n:012d}")


def id_of(j: IndexJob) -> int:
    return int(j.doc_id[-12:])


async def test_local_queue_is_fifo_and_bounded():
    q = LocalQueue(maxsize=2)
    await q.enqueue(job(1))
    await q.enqueue(job(2))
    with pytest.raises(QueueFull):                     # 背压：放不进去必须报错，不能悄悄丢
        await q.enqueue(job(3))
    assert await q.size() == 2
    assert [id_of(await q.get()), id_of(await q.get())] == [1, 2]
    with pytest.raises(ValueError):                    # 非法 doc_id 进不了队列
        IndexJob(tenant_id="t1", doc_id="not-a-uuid")
    with pytest.raises(ValueError):
        IndexJob(tenant_id="  ", doc_id=job(1).doc_id)


async def test_close_rejects_new_jobs_but_drains_pending():
    q = LocalQueue()
    await q.enqueue(job(1))
    await q.close()
    with pytest.raises(QueueClosed):
        await q.enqueue(job(2))
    assert id_of(await q.get()) == 1                   # 关闭前已入队的仍要处理完
    with pytest.raises(QueueClosed):
        await q.get()


def test_factory_picks_backend():
    reset_queue()
    assert isinstance(get_queue("local"), LocalQueue)
    assert isinstance(get_queue("redis"), RedisQueue)   # 只构造不连接；真实读写见 tests/integration
    with pytest.raises(ValueError):
        get_queue("kafka")
    reset_queue()


async def test_startup_reconcile_skipped_for_non_local_backend(monkeypatch):
    """多副本各扫一遍会把别的副本正在处理的文档再排一遍，所以非 local 后端不在启动时对账。"""
    import app.lifespan as lifespan
    enqueued: list[IndexJob] = []
    monkeypatch.setattr(lifespan, "get_settings",
                        lambda: SimpleNamespace(queue=SimpleNamespace(backend="redis")))
    await lifespan._startup_reconcile(SimpleNamespace(enqueue=enqueued.append))
    assert enqueued == []


class FakeIndex:
    def __init__(self, crash_on: frozenset[int] = frozenset()) -> None:
        self.calls: list[str] = []
        self.crash_on = crash_on

    async def __call__(self, doc_id: str, tenant_id: str) -> str:
        self.calls.append(f"{tenant_id}/{doc_id}")
        if int(doc_id[-12:]) in self.crash_on:
            raise ConnectionError("db down")           # 模拟 indexer 之外的异常
        return doc_id


async def test_worker_consumes_in_order_and_survives_crash():
    q = LocalQueue()
    for n in (1, 2, 3):
        await q.enqueue(job(n))
    await q.close()                                    # 取空后 worker 应正常退出
    fake = FakeIndex(crash_on=frozenset({2}))
    await IndexWorker(q, fake).run()
    assert fake.calls == [f"t1/{job(n).doc_id}" for n in (1, 2, 3)]   # 中间崩了不影响后面
