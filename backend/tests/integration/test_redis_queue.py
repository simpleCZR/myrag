"""RedisQueue 集成测试：用真 Redis，没起就跳过。只用一个测试专用的 key，前后各清一次。"""

import asyncio
import time
import pytest
from redis import asyncio as aioredis
from redis.exceptions import RedisError

import app.core.queue.redis as rq
from app.core.config.settings import get_settings
from app.core.queue.base import QueueClosed, QueueFull
from app.core.queue.redis import RedisQueue
from redis import Redis

URL = get_settings().redis.url
KEY = "rag:test:queue"


def _redis_up() -> bool:
    try:
        return bool(Redis.from_url(URL, socket_connect_timeout=1).ping())
    except RedisError:
        return False


pytestmark = pytest.mark.skipif(not _redis_up(), reason="Redis 未运行")


def _job(n: int):
    return rq.IndexJob(tenant_id="t-redis", doc_id=f"00000000-0000-0000-0000-{n:012d}")


@pytest.fixture
async def q():
    client = aioredis.from_url(URL)
    await client.delete(KEY)
    yield RedisQueue(URL, maxsize=3, key=KEY)
    await client.delete(KEY)
    await client.aclose()


async def test_roundtrip_keeps_order_and_fields(q):
    await q.enqueue(_job(1))
    await q.enqueue(_job(2))
    assert await q.size() == 2
    assert [await q.get(), await q.get()] == [_job(1), _job(2)]


async def test_two_instances_share_one_queue(q):
    other = RedisQueue(URL, maxsize=3, key=KEY)        # 相当于另一个进程
    await other.enqueue(_job(7))
    assert await q.get() == _job(7)                   # 这一个是 4-4 要解决的核心场景


async def test_full_rejects_and_keeps_size(q):
    for n in range(3):
        await q.enqueue(_job(n))
    with pytest.raises(QueueFull):
        await q.enqueue(_job(99))
    assert await q.size() == 3


async def test_get_waits_then_wakes_on_enqueue(q):
    t = asyncio.create_task(q.get())
    await asyncio.sleep(0.3)
    assert not t.done()
    await q.enqueue(_job(5))
    assert await asyncio.wait_for(t, 5) == _job(5)


async def test_close_rejects_new_and_drains_rest(q):
    await q.enqueue(_job(1))
    await q.close()
    with pytest.raises(QueueClosed):
        await q.enqueue(_job(2))
    assert await q.get() == _job(1)                   # 关闭前入队的仍要处理完
    with pytest.raises(QueueClosed):
        await q.get()


async def test_malformed_item_is_skipped(q):
    client = aioredis.from_url(URL)
    try:
        await client.rpush(KEY, "not-json")
        await q.enqueue(_job(3))
        assert await q.get() == _job(3)               # 坏的丢掉，不堵住后面的
    finally:
        await client.aclose()

async def test_lock_is_exclusive_and_release_is_owner_only():
    client = aioredis.from_url(URL)
    key = "rag:test:lock"
    a, b = (rq.RedisLock(client, key, 60_000) for _ in range(2))
    try:
        assert await a.acquire() is True
        assert await b.acquire() is False                 # 同一时刻只有一个持有者
        await b.release()
        assert await client.exists(key) == 1               # 不是自己的锁，释放不掉
        await a.release()
        assert await b.acquire() is True                  # 释放后别人能拿到
    finally:
        await client.delete(key)
        await client.aclose()


async def test_lock_expires_so_a_dead_holder_cannot_block_forever():
    """持有者“崩了”不释放：锁过期后别人能拿到。用 Redis 自己的视角等 key 消失，不依赖宿主机时钟。"""
    client = aioredis.from_url(URL)
    key = "rag:test:lock"
    try:
        assert await rq.RedisLock(client, key, 100).acquire() is True
        deadline = time.monotonic() + 5
        while await client.exists(key) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert await client.exists(key) == 0, f"lock did not expire, pttl={await client.pttl(key)}"
        assert await rq.RedisLock(client, key, 60_000).acquire() is True
    finally:
        await client.delete(key)
        await client.aclose()
