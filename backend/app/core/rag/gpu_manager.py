"""GPU 信号量 + 空闲卸载状态机（§3.4.7，红线 22）。

规则：
- 全局串行：同时占用 GPU 的调用数 ≤ semaphore_limit（单机档 = 1）
- 互斥：本地 VLM（临时占用）与常驻模型（embedding 等）不同时在卡上；本地 VLM 等待时，新来的常驻请求排队在后，防饿死
- 空闲卸载：全部释放后超过 unload_idle_minutes，触发 unload 钩子；下次使用常驻槽位前触发 reload 钩子
- gpu.enabled=False（集群档）：槽位直通，本地 VLM 一律不可用
- enable_local_vlm=False（红线 22）：本地 VLM 一律不可用，调用方自行降级
时钟与 sleep 可注入，状态机可用模拟时间做 UT。
"""
from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from enum import StrEnum
from typing import Any

from app.core.config.settings import get_settings


class GPUUse(StrEnum):
    RESIDENT = "resident"     # 常驻：embedding / 本地 rerank
    LOCAL_VLM = "local_vlm"    # 临时：本地 VLM


class GPUUnavailableError(RuntimeError):
    """本地 VLM 被配置关闭；调用方必须降级，不得重试。"""


async def _default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _call_hook(hook: Callable[[], Any]) -> None:
    result = hook()
    if inspect.isawaitable(result):
        await result


class GPUManager:
    def __init__(self, gpu_cfg, *, now: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] | None = None) -> None:
        self.enabled = bool(gpu_cfg.enabled)
        self.limit = int(gpu_cfg.semaphore_limit) if self.enabled else 0
        if self.enabled and self.limit < 1:
            raise ValueError("gpu.enabled=True 时 semaphore_limit 必须 >= 1")
        self.unload_idle_minutes = float(gpu_cfg.unload_idle_minutes or 0)
        self.enable_local_vlm = bool(gpu_cfg.enable_local_vlm)
        self._now = now
        self._sleep = sleep or _default_sleep

        self._cond: asyncio.Condition | None = None      # 首次使用时再建（绑定当前事件循环）
        self._active = {GPUUse.RESIDENT: 0, GPUUse.LOCAL_VLM: 0}
        self._pending_vlm = 0
        self._idle_deadline: float | None = None
        self._watcher: asyncio.Task | None = None
        self._resident_loaded = True
        self._on_unload: list[Callable[[], Any]] = []
        self._on_reload: list[Callable[[], Any]] = []
        self.last_hook_errors: dict[str, list[str]] = {}

    # ── 注册 ──
    def add_unload_hook(self, hook: Callable[[], Any]) -> None:
        self._on_unload.append(hook)

    def add_reload_hook(self, hook: Callable[[], Any]) -> None:
        self._on_reload.append(hook)

    @property
    def can_use_local_vlm(self) -> bool:
        return self.enabled and self.enable_local_vlm

    @property
    def total_active(self) -> int:
        return sum(self._active.values())

    # ── 获取 / 释放 ──
    def _ensure(self) -> asyncio.Condition:
        if self._cond is None:
            self._cond = asyncio.Condition()
        return self._cond

    def _blocked(self, use: GPUUse) -> bool:
        if use is GPUUse.LOCAL_VLM:
            return self.total_active > 0
        return (self._active[GPUUse.LOCAL_VLM] > 0 or self._pending_vlm > 0
                or self.total_active >= self.limit)

    async def acquire(self, use: GPUUse = GPUUse.RESIDENT) -> None:
        if use not in GPUUse:
            raise ValueError(f"未知 GPU 用途: {use!r}")
        if not self.enabled:
            if use is GPUUse.LOCAL_VLM:
                raise GPUUnavailableError("GPU 未启用（集群档），本地 VLM 不可用")
            return                                    # 直通：本进程不持有模型
        if use is GPUUse.LOCAL_VLM and not self.enable_local_vlm:
            raise GPUUnavailableError("enable_local_vlm=False：本地 VLM 被关闭，请降级")

        is_vlm = use is GPUUse.LOCAL_VLM
        cond = self._ensure()
        async with cond:
            if is_vlm:
                self._pending_vlm += 1
            try:
                while self._blocked(use):
                    await cond.wait()
            except BaseException:                     # 等待中被取消：撤回登记并唤醒他人
                if is_vlm:
                    self._pending_vlm -= 1
                cond.notify_all()
                raise
            if is_vlm:
                self._pending_vlm -= 1
            self._active[use] += 1
            self._cancel_watcher()
            if use is GPUUse.RESIDENT and not self._resident_loaded:
                self._resident_loaded = True
                await self._run_hooks("reload")
            cond.notify_all()

    async def release(self, use: GPUUse = GPUUse.RESIDENT) -> None:
        if not self.enabled:
            return
        cond = self._ensure()
        async with cond:
            self._active[use] = max(0, self._active[use] - 1)
            if self.total_active == 0 and self.unload_idle_minutes > 0:
                self._idle_deadline = self._now() + self.unload_idle_minutes * 60
                self._watcher = asyncio.create_task(self._idle_watcher())
            cond.notify_all()

    @asynccontextmanager
    async def slot(self, use: GPUUse = GPUUse.RESIDENT):
        await self.acquire(use)
        try:
            yield
        finally:
            await self.release(use)

    async def aclose(self) -> None:
        self._cancel_watcher()

    # ── 空闲卸载状态机 ──
    def _cancel_watcher(self) -> None:
        task, self._watcher, self._idle_deadline = self._watcher, None, None
        if task:
            task.cancel()

    async def _idle_watcher(self) -> None:
        try:
            while True:
                async with self._cond:
                    deadline = self._idle_deadline
                    if deadline is None or self.total_active > 0:
                        return
                    remaining = deadline - self._now()
                    if remaining <= 0:
                        break
                await self._sleep(remaining)
            async with self._cond:                    # 重新上锁：期间可能有新占用
                if self._idle_deadline is None or self.total_active > 0:
                    return
                self._resident_loaded = False
                self._idle_deadline, self._watcher = None, None
                await self._run_hooks("unload")
        except asyncio.CancelledError:
            pass

    async def _run_hooks(self, kind: str) -> None:
        hooks = self._on_unload if kind == "unload" else self._on_reload
        results = await asyncio.gather(*(_call_hook(h) for h in hooks), return_exceptions=True)
        errs = [f"{type(r).__name__}: {r}" for r in results if isinstance(r, BaseException)]
        if errs:
            self.last_hook_errors.setdefault(kind, []).extend(errs)

    def status(self) -> dict:
        idle = None if self._idle_deadline is None else max(0.0, self._idle_deadline - self._now())
        return {"enabled": self.enabled, "limit": self.limit,
                "active_resident": self._active[GPUUse.RESIDENT],
                "active_local_vlm": self._active[GPUUse.LOCAL_VLM],
                "pending_local_vlm": self._pending_vlm,
                "resident_loaded": self._resident_loaded,
                "idle_for_seconds": idle, "can_use_local_vlm": self.can_use_local_vlm}


_MANAGER: GPUManager | None = None


def get_gpu_manager() -> GPUManager:
    """进程级单例，按 settings.gpu 装配。"""
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = GPUManager(get_settings().gpu)
    return _MANAGER


def reset_for_test() -> None:
    global _MANAGER
    _MANAGER = None
