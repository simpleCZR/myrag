"""并发闸（§2.5.2 第 5 条）：工厂出口壳 _GatedModel——限 1 时并发不超 1；排队超时抛 LLMGateTimeout 且名额归还；bind_tools 仍可用；属性转发。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.core.models import factory


class _Slow:
    def __init__(self) -> None:
        self.inflight = 0
        self.peak = 0

    async def ainvoke(self, input, config=None, **kw):
        self.inflight += 1
        self.peak = max(self.peak, self.inflight)
        try:
            await asyncio.sleep(0.05)
            return "ok"
        finally:
            self.inflight -= 1

    def bind_tools(self, tools, **kw):
        return self


def _settings(monkeypatch, *, limit: int, timeout: float) -> None:
    monkeypatch.setattr("app.core.config.settings.get_settings", lambda: SimpleNamespace(agent=SimpleNamespace(llm_max_concurrency=limit, node_timeout_seconds=timeout)))


def test_gate_limits_concurrency(monkeypatch):
    _settings(monkeypatch, limit=1, timeout=5.0)
    slow = _Slow()
    gated = factory._GatedModel(slow)

    async def body():
        await asyncio.gather(*(gated.ainvoke("x") for _ in range(4)))

    asyncio.run(body())
    assert slow.peak == 1


def test_gate_queue_timeout(monkeypatch):
    _settings(monkeypatch, limit=1, timeout=0.05)
    slow = _Slow()
    gated = factory._GatedModel(slow)

    async def body():
        first = asyncio.create_task(gated.ainvoke("hold"))
        await asyncio.sleep(0.01)
        with pytest.raises(factory.LLMGateTimeout):
            await asyncio.wait_for(gated.ainvoke("second"), 2.0)
        assert await first == "ok"
        assert await gated.ainvoke("third") == "ok"

    asyncio.run(body())


def test_gate_bind_tools_and_passthrough(monkeypatch):
    _settings(monkeypatch, limit=2, timeout=5.0)
    slow = _Slow()
    slow.model_name = "fake"
    bound = factory._GatedModel(slow).bind_tools([])
    assert isinstance(bound, factory._GatedModel) and bound.model_name == "fake"
    assert "_GatedModel(" in repr(bound)

    async def body():
        assert await bound.ainvoke("q") == "ok"
        assert await bound.abatch(["a", "b"]) == ["ok", "ok"]

    asyncio.run(body())
