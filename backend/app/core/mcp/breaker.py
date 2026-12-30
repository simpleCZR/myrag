"""MCP 客户端熔断器（MB-3a-3）。

纯逻辑、无 I/O：只做计数与状态机，时间通过注入的 clock 获取（便于测试）。
三条规则任一满足即开路：
  R1 连续失败 >= consecutive
  R2 最近 window 次调用中样本 >= min_calls 且失败率 >= fail_rate
  R3 半开探测失败
开路持续 open_seconds 后（惰性，在下一次 before_call 时转换）进入半开，最多 half_open_max 次探测：
任一探测成功 → 关闭并清空计数；任一失败 → 重新开路（计时重置）。
非线程安全：调用方应在同一事件循环内串行使用。
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, Optional


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class BreakerOpen(RuntimeError):
    """调用被熔断器拒绝；上层应翻译成传输层/工具层错误。"""

    def __init__(self, name: str, state: BreakerState, retry_in: Optional[float]) -> None:
        self.name = name
        self.state = state
        self.retry_in = retry_in
        tip = state.value if retry_in is None else f"{state.value}, retry in {retry_in:.1f}s"
        super().__init__(f"mcp[{name}] breaker {tip}")


@dataclass(frozen=True)
class BreakerConfig:
    window: int = 20            # 统计窗口：保留最近 window 次调用
    min_calls: int = 5          # 样本数达到此值才评估失败率
    fail_rate: float = 0.5      # 失败率阈值
    consecutive: int = 5        # 连续失败阈值
    open_seconds: float = 30.0  # 开路持续时间
    half_open_max: int = 3       # 半开探测上限

    def __post_init__(self) -> None:
        if self.window < 1 or self.min_calls < 1 or self.min_calls > self.window:
            raise ValueError(f"window/min_calls 非法: {self.window}/{self.min_calls}")
        if not 0 < self.fail_rate <= 1:
            raise ValueError(f"fail_rate 须在 (0, 1]: {self.fail_rate}")
        if self.consecutive < 1 or self.half_open_max < 1:
            raise ValueError(f"consecutive/half_open_max 须 >= 1: {self.consecutive}/{self.half_open_max}")
        if not self.open_seconds > 0:
            raise ValueError(f"open_seconds 须 > 0: {self.open_seconds}")


@dataclass
class _Sample:
    ts: float
    ok: bool


class CircuitBreaker:
    """每个服务名一个实例。用法：调用前 before_call()（可能抛 BreakerOpen），调用后 record_success/record_failure。"""

    def __init__(self, name: str, config: Optional[BreakerConfig] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name = name
        self.cfg = config or BreakerConfig()
        self._clock = clock
        self._samples: Deque[_Sample] = deque()
        self._state = BreakerState.CLOSED
        self._consec_fail = 0
        self._opened_at = 0.0
        self._probes = 0

    @property
    def state(self) -> BreakerState:
        return self._state

    def snapshot(self) -> dict:
        """给健康检查 / 日志用的只读快照。"""
        n = len(self._samples)
        fails = sum(1 for s in self._samples if not s.ok)
        return {"name": self.name, "state": self._state.value, "samples": n,
                "fail_rate": (fails / n) if n else 0.0, "consecutive_failures": self._consec_fail}

    def before_call(self, now: Optional[float] = None) -> BreakerState:
        """调用前检查；不允许时抛 BreakerOpen，否则返回当前状态（半开态计入一次探测）。"""
        now = self._clock() if now is None else now
        self._refresh_state(now)
        if self._state is BreakerState.OPEN:
            raise BreakerOpen(self.name, self._state, max(0.0, self.cfg.open_seconds - (now - self._opened_at)))
        if self._state is BreakerState.HALF_OPEN:
            if self._probes >= self.cfg.half_open_max:
                raise BreakerOpen(self.name, self._state, None)
            self._probes += 1
        return self._state

    def record_success(self, now: Optional[float] = None) -> BreakerState:
        return self._record(True, self._clock() if now is None else now)

    def record_failure(self, now: Optional[float] = None) -> BreakerState:
        return self._record(False, self._clock() if now is None else now)

    def reset(self) -> None:
        self._state = BreakerState.CLOSED
        self._samples.clear()
        self._consec_fail = 0
        self._probes = 0
        self._opened_at = 0.0

    def _refresh_state(self, now: float) -> None:
        if self._state is BreakerState.OPEN and now - self._opened_at >= self.cfg.open_seconds:
            self._state = BreakerState.HALF_OPEN
            self._probes = 0

    def _record(self, ok: bool, now: float) -> BreakerState:
        if self._state is BreakerState.HALF_OPEN:
            if ok:
                self.reset()
            else:
                self._trip(now)
            return self._state
        self._samples.append(_Sample(now, ok))
        while len(self._samples) > self.cfg.window:
            self._samples.popleft()
        self._consec_fail = 0 if ok else self._consec_fail + 1
        if self._consec_fail >= self.cfg.consecutive or (
                len(self._samples) >= self.cfg.min_calls and self._fail_rate() >= self.cfg.fail_rate):
            self._trip(now)
        return self._state

    def _fail_rate(self) -> float:
        if not self._samples:
            return 0.0
        return sum(1 for s in self._samples if not s.ok) / len(self._samples)

    def _trip(self, now: float) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = now
        self._probes = 0
