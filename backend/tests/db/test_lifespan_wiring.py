"""lifespan 接线（需要 PG，启动对账要查库）：checkpoint 清扫循环必须被拉起，interval 取 settings，local 队列不带锁，退出时被 cancel。
5d8a09c 只提交了 app/core 下的文件，app/lifespan.py 的接线漏在工作区——这个测试就是为了让这种漏在跑测试时暴露。"""
import asyncio

from app.core.config.settings import get_settings
from app.core.models import factory
from app.core.queue import reset_queue
from app import lifespan as ls

async def _scenario(seen: dict) -> None:
    async with ls.lifespan(None):
        await asyncio.sleep(0.05)
        assert seen["interval"] == get_settings().agent.checkpoint_cleanup_interval_seconds
        assert seen["lock"] is None                         # local 队列单进程：_checkpoint_lock 返回 None
    assert seen["cancelled"], "退出 lifespan 时 checkpoint_task 没有 cancel"

def test_checkpoint_cleanup_loop_is_wired_and_cancelled(monkeypatch):
    monkeypatch.setenv("CONFIG_ENV_queue__backend", "local")
    get_settings.cache_clear(); reset_queue(); factory.reset_for_test()
    seen = {"interval": None, "lock": "unset", "cancelled": False}

    async def fake_loop(*, interval, lock=None):
        seen["interval"], seen["lock"] = interval, lock
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise

    monkeypatch.setattr(ls, "checkpoint_cleanup_loop", fake_loop)     # 没接线时这里 AttributeError：测试红
    try:
        asyncio.run(_scenario(seen))
    finally:
        get_settings.cache_clear(); factory.reset_for_test(); reset_queue()
