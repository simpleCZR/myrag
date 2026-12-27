"""Redis 队列（独立 worker 进程或多副本时用）。api 与 worker 可以不在同一进程。

- 一个列表，LPUSH 入队、RPOP 出队，先进先出；里面只有 (tenant_id, doc_id) 的 JSON。
- 有界：入队用一段 Lua 做"先看长度再入队"，长度到 maxsize 就拒绝，两步之间不会被别的副本插队。
- close() 只关本进程：标志不进 Redis，否则一个副本关闭会让其它副本也取不到任务。
- 取出即出队，没有确认回执。worker 处理途中崩溃，这条任务就没了，文档停在中间状态，
  靠对账按 documents.status 重新入队（§3.4.4）。用这个后端之前必须有定时对账。
- Redis 连不上时 get 会等一会儿再试，不让 worker 因此退出；enqueue 的连接错误原样抛出。
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid

from redis import asyncio as aioredis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.core.queue.base import IndexJob, QueueClosed, QueueFull

logger = logging.getLogger(__name__)

DEFAULT_KEY = "rag:queue:index"
POP_TIMEOUT = 2        # BRPOP 单次最多等几秒；取短一点，close() 才能及时被看到
RETRY_DELAY = 2       # Redis 连不上时隔多久再试

# 原子入队：满了返回 0，否则入队并返回 1
_ENQUEUE = """
if redis.call('LLEN', KEYS[1]) >= tonumber(ARGV[1]) then
  return 0
end
redis.call('LPUSH', KEYS[1], ARGV[2])
return 1
"""


class RedisQueue:
    def __init__(self, url: str, maxsize: int = 1000, key: str = DEFAULT_KEY) -> None:
        self._client = aioredis.from_url(url)
        self._maxsize = maxsize
        self._key = key
        self._closed = False

    async def enqueue(self, job: IndexJob) -> None:
        if self._closed:
            raise QueueClosed("queue is closed")
        payload = json.dumps({"tenant_id": job.tenant_id, "doc_id": job.doc_id})
        accepted = await self._client.eval(_ENQUEUE, 1, self._key, self._maxsize, payload)
        if not accepted:
            raise QueueFull(f"queue is full (maxsize={self._maxsize})")

    async def get(self) -> IndexJob:
        while True:
            if self._closed:                       # 已关闭：不再等，取空即退出
                raw = await self._client.rpop(self._key)
                if raw is None:
                    raise QueueClosed("queue is closed and drained")
            else:
                try:
                    item = await self._client.brpop(self._key, timeout=POP_TIMEOUT)
                except (RedisConnectionError, RedisTimeoutError):
                    await asyncio.sleep(RETRY_DELAY)
                    continue
                if item is None:                  # 这两秒没有任务，回头看一眼是否已关闭
                    continue
                _, raw = item
            job = _decode(raw)
            if job is not None:
                return job

    async def size(self) -> int:
        return int(await self._client.llen(self._key))

    async def close(self) -> None:
        self._closed = True


def _decode(raw: bytes | str) -> IndexJob | None:
    """队列里的内容按规定是合法任务；不是就记日志丢掉。"""
    try:
        data = json.loads(raw)
        return IndexJob(tenant_id=data["tenant_id"], doc_id=data["doc_id"])
    except (ValueError, KeyError, TypeError) as e:
        logger.error("dropped malformed queue item: %r (%s)", raw, e)
        return None

# 对账锁：SET NX PX，只有 key 不存在时才设得进去
_LOCK_ON = """
if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'PX', ARGV[2]) then
  return 1
end
return 0
"""
# 只删自己上的锁，避免误删别人刚拿到的那把
_LOCK_OFF = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""


class RedisLock:
    """一次性令牌锁。持有者进程崩了，key 过了 ttl 自动失效，别的副本接着能拿到。"""

    def __init__(self, client, key: str, ttl_ms: int) -> None:
        self._client = client
        self._key = key
        self._ttl_ms = ttl_ms
        self._token: str | None = None

    async def acquire(self) -> bool:
        self._token = uuid.uuid4().hex
        return bool(await self._client.eval(_LOCK_ON, 1, self._key, self._token, self._ttl_ms))

    async def release(self) -> None:
        if self._token is not None:
            await self._client.eval(_LOCK_OFF, 1, self._key, self._token)
            self._token = None
