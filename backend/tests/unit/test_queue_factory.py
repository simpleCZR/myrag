"""队列工厂：未知的后端拒绝；redis 后端只构造、不连接。非 local 后端跳过启动对账。"""

from types import SimpleNamespace

import app.lifespan as lifespan
import pytest

from app.core.queue import get_queue
from app.core.queue.redis import RedisQueue


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown queue backend"):
        get_queue("s3")


def test_redis_backend_is_built_without_connecting():
    assert isinstance(get_queue("redis"), RedisQueue)


async def test_startup_reconcile_skipped_for_non_local_backend(monkeypatch):
    enqueued = []
    monkeypatch.setattr(lifespan, "get_settings",
                        lambda: SimpleNamespace(queue=SimpleNamespace(backend="redis")))
    await lifespan._startup_reconcile(SimpleNamespace(enqueue=enqueued.append))
    assert enqueued == []
