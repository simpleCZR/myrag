"""M03-③ gpu_manager UT：全局串行、本地 VLM 互斥 + 防饿死、配置闸门、模拟时间下的空闲卸载。"""
import asyncio

import pytest

from app.core.config.settings import GPUConfig
from app.core.rag.gpu_manager import GPUManager, GPUUnavailableError, GPUUse, get_gpu_manager, reset_for_test


def cfg(enabled=True, limit=1, idle=0, local_vlm=True) -> GPUConfig:
    return GPUConfig(enabled=enabled, semaphore_limit=limit, unload_idle_minutes=idle, enable_local_vlm=local_vlm)


async def ticks(n: int = 10) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


async def test_disabled_gpu_is_passthrough_and_blocks_local_vlm():
    g = GPUManager(cfg(enabled=False, limit=0))
    assert g.limit == 0 and g.can_use_local_vlm is False
    events = []
    async def w(n):
        async with g.slot():
            events.append(f"in{n}")
            await ticks()
            events.append(f"out{n}")
    await asyncio.gather(w(1), w(2))
    assert events == ["in1", "in2", "out1", "out2"]
    with pytest.raises(GPUUnavailableError):
        async with g.slot(GPUUse.LOCAL_VLM):
            pass


async def test_serial_with_limit_one():
    g = GPUManager(cfg())
    events = []
    async def w(n):
        async with g.slot():
            events.append(f"in{n}")
            await ticks()
            events.append(f"out{n}")
    await asyncio.gather(w(1), w(2))
    assert events == ["in1", "out1", "in2", "out2"]


async def test_local_vlm_blocked_when_flag_off():
    g = GPUManager(cfg(local_vlm=False))
    assert g.enabled and g.can_use_local_vlm is False
    with pytest.raises(GPUUnavailableError):
        async with g.slot(GPUUse.LOCAL_VLM):
            pass
    async with g.slot():
        pass

def test_limit_two_admits_two_concurrent():
    g = GPUManager(cfg(limit=2))

    async def scenario():
        events = []
        async def w(n):
            async with g.slot():
                events.append(f"in{n}")
                await ticks()
                events.append(f"out{n}")
        await asyncio.gather(w(1), w(2), w(3))
        assert events[:2] == ["in1", "in2"]
        assert max(events.index("out1"), events.index("out2")) < events.index("in3")
        await g.aclose()
    asyncio.run(scenario())


def test_local_vlm_exclusive_and_not_starved():
    g = GPUManager(cfg())

    async def scenario():
        events = []
        hold_r1, hold_v = asyncio.Event(), asyncio.Event()

        async def r1():
            async with g.slot():
                events.append("r1")
                await hold_r1.wait()

        async def vlm():
            async with g.slot(GPUUse.LOCAL_VLM):
                events.append("vlm")
                await hold_v.wait()

        async def r2():
            async with g.slot():
                events.append("r2")

        t1 = asyncio.create_task(r1())
        await ticks()
        tv = asyncio.create_task(vlm())
        await ticks()
        assert events == ["r1"]                                  # VLM 被常驻挡住
        t2 = asyncio.create_task(r2())
        await ticks()
        assert events == ["r1"]                                  # r2 排在等待中的 VLM 之后（防饿死）
        hold_r1.set()
        await t1
        await ticks()
        assert events == ["r1", "vlm"]
        hold_v.set()
        await tv
        await t2
        assert events == ["r1", "vlm", "r2"]
        assert g.total_active == 0
    asyncio.run(scenario())

def test_enabled_with_zero_limit_rejected():
    with pytest.raises(ValueError):
        GPUManager(cfg(limit=0))


class SimClock:
    """模拟时钟：sleep 立即推进时间。"""
    def __init__(self):
        self.t = 1000.0
        self.sleeps: list[float] = []

    def now(self):
        return self.t

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


def test_idle_unload_then_reload_on_next_use():
    clock = SimClock()
    g = GPUManager(cfg(idle=30), now=clock.now, sleep=clock.sleep)
    calls = []
    g.add_unload_hook(lambda: calls.append("unload"))
    g.add_reload_hook(lambda: calls.append("reload"))

    async def scenario():
        async with g.slot():
            pass                                                 # 释放后进入空闲，启动 watcher
        await ticks()
        assert calls == ["unload"] and clock.sleeps == [1800.0]   # 30 分钟
        assert g.status()["resident_loaded"] is False
        async with g.slot():
            assert calls == ["unload", "reload"]                  # 下次使用先 reload
            assert g.status()["resident_loaded"] is True
        await ticks()
        assert calls == ["unload", "reload", "unload"]
        await g.aclose()
    asyncio.run(scenario())


class GatedClock:
    """sleep 挂起直到放行，用来测「空闲期间被占用则取消卸载」。"""
    def __init__(self):
        self.t = 1000.0
        self.gate = asyncio.Event()

    def now(self):
        return self.t

    async def sleep(self, seconds):
        await self.gate.wait()
        self.t += seconds

async def test_acquire_during_idle_cancels_unload():
    clock = GatedClock()
    g = GPUManager(cfg(idle=30), now=clock.now, sleep=clock.sleep)
    calls = []
    g.add_unload_hook(lambda: calls.append("unload"))

    async with g.slot():
        pass                                                 # 进入空闲，watcher① 启动
    await ticks()
    assert g.status()["idle_for_seconds"] is not None

    await g.acquire()                                        # 空闲期内再次占用：取消 watcher①，且不释放
    await ticks()
    assert g.status()["idle_for_seconds"] is None
    clock.gate.set()                                         # 时间流逝 30 分钟，但无人计时
    await ticks()
    assert calls == [] and g.status()["resident_loaded"] is True

    await g.release()                                        # 释放后重新计时 → 这次应该卸载
    await ticks()
    assert calls == ["unload"]
    await g.aclose()



def test_unload_hook_error_does_not_block_others():
    clock = SimClock()
    g = GPUManager(cfg(idle=1), now=clock.now, sleep=clock.sleep)
    calls = []
    g.add_unload_hook(lambda: calls.append("a"))
    g.add_unload_hook(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    g.add_unload_hook(lambda: calls.append("c"))

    async def scenario():
        async with g.slot():
            pass
        await ticks()
        assert calls == ["a", "c"]
        assert len(g.last_hook_errors["unload"]) == 1
        await g.aclose()
    asyncio.run(scenario())


def test_no_idle_unload_when_minutes_zero():
    clock = SimClock()
    g = GPUManager(cfg(idle=0), now=clock.now, sleep=clock.sleep)

    async def scenario():
        async with g.slot():
            pass
        await ticks()
        assert clock.sleeps == [] and g.status()["resident_loaded"] is True
    asyncio.run(scenario())


def test_get_gpu_manager_is_process_singleton():
    reset_for_test()
    a = get_gpu_manager()
    assert a is get_gpu_manager()
    reset_for_test()
    assert get_gpu_manager() is not a
    reset_for_test()
