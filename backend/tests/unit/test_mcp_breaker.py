"""CircuitBreaker 单测：配置校验、R1/R2 开路、开路→半开→探测、半开上限与失败重开、窗口裁剪与快照。"""
import pytest

from app.core.mcp.breaker import BreakerConfig, BreakerOpen, BreakerState, CircuitBreaker


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def make(**cfg):
    clk = Clock()
    return CircuitBreaker("web", BreakerConfig(**cfg), clk), clk


def test_config_validation():
    with pytest.raises(ValueError):
        BreakerConfig(window=0)
    with pytest.raises(ValueError):
        BreakerConfig(min_calls=6, window=5)
    with pytest.raises(ValueError):
        BreakerConfig(fail_rate=0)
    with pytest.raises(ValueError):
        BreakerConfig(open_seconds=0)
    assert BreakerConfig().window == 20


def test_r1_consecutive_failures_trip():
    b, _ = make(consecutive=3, window=10, min_calls=10)
    for _ in range(2):
        assert b.record_failure() is BreakerState.CLOSED
    assert b.record_failure() is BreakerState.OPEN
    with pytest.raises(BreakerOpen) as ei:
        b.before_call()
    assert ei.value.state is BreakerState.OPEN
    assert "mcp[web]" in str(ei.value) and "retry in 30.0s" in str(ei.value)


def test_r2_fail_rate_trips_only_after_min_calls():
    b, _ = make(window=10, min_calls=4, fail_rate=0.5, consecutive=100)
    b.record_failure()
    b.record_failure()          # 2/2 = 100%，但样本 < min_calls → 不开
    assert b.state is BreakerState.CLOSED
    b.record_success()
    b.record_failure()          # 3/4 = 75% >= 50% → 开
    assert b.state is BreakerState.OPEN


def test_open_then_half_open_probe_success_closes():
    b, clk = make(consecutive=1, open_seconds=30)
    b.record_failure()
    with pytest.raises(BreakerOpen):
        b.before_call()
    clk.advance(29)
    with pytest.raises(BreakerOpen):
        b.before_call()
    clk.advance(1)
    assert b.state is BreakerState.OPEN            # 惰性转换：在 before_call 时发生
    assert b.before_call() is BreakerState.HALF_OPEN
    assert b.record_success() is BreakerState.CLOSED
    assert b.snapshot()["samples"] == 0


def test_half_open_limit_and_probe_failure_reopens():
    b, clk = make(consecutive=1, open_seconds=10, half_open_max=2)
    b.record_failure()
    clk.advance(10)
    assert b.before_call() is BreakerState.HALF_OPEN
    assert b.before_call() is BreakerState.HALF_OPEN
    with pytest.raises(BreakerOpen) as ei:
        b.before_call()                            # 第 3 次探测超上限
    assert ei.value.state is BreakerState.HALF_OPEN and ei.value.retry_in is None
    assert b.record_failure() is BreakerState.OPEN  # 探测失败 → 重新开路，计时重置
    clk.advance(5)
    with pytest.raises(BreakerOpen):
        b.before_call()


def test_window_trims_and_snapshot():
    b, _ = make(window=3, min_calls=3, fail_rate=1.0, consecutive=100)
    b.record_failure()
    b.record_failure()
    b.record_success()
    b.record_success()
    s = b.snapshot()
    assert s["samples"] == 3 and abs(s["fail_rate"] - 1 / 3) < 1e-9 and s["consecutive_failures"] == 0
