"""队列模块：抽象、进程内实现、工厂。业务代码只用 IndexJob / TaskQueue / get_queue。"""
from __future__ import annotations

from app.core.config.settings import get_settings
from app.core.queue.base import IndexJob, QueueClosed, QueueFull, TaskQueue
from app.core.queue.local import LocalQueue

__all__ = ["IndexJob", "LocalQueue", "QueueClosed", "QueueFull", "RedisQueue",
           "TaskQueue", "get_queue", "reset_queue"]

_queue: TaskQueue | None = None


def get_queue(backend: str | None = None) -> TaskQueue:
    """进程内单例。backend 不传时取 settings.queue.backend；显式传入只用于测试。"""
    global _queue
    if backend is None and _queue is not None:
        return _queue
    kind = backend or get_settings().queue.backend
    if kind == "local":
        made: TaskQueue = LocalQueue(get_settings().queue.maxsize)
    elif kind == "redis":
        from app.core.queue.redis import RedisQueue     # 按需导入：没装 redis 也能用 local
        settings = get_settings()
        made = RedisQueue(settings.redis.url, settings.queue.maxsize)
    else:
        raise ValueError(f"unknown queue backend: {kind!r}")
    if backend is None:
        _queue = made
    return made


def reset_queue() -> None:
    """测试和 lifespan 关闭时调用。"""
    global _queue
    _queue = None
