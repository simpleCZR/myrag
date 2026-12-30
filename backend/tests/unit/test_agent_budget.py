"""BudgetGuard（红线 26 第四道）：累计 token 触顶 → agent_node 不调模型，返回 forced + token_budget；未触顶照常调模型。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from app.core.agent import nodes


class _FakeModel:
    def __init__(self) -> None:
        self.calls = 0

    def bind_tools(self, tools, **kw):
        return self

    async def ainvoke(self, messages, config=None, **kw):
        self.calls += 1
        return AIMessage(content="done")


def _settings(monkeypatch, *, budget: int) -> None:
    monkeypatch.setattr(nodes, "get_settings", lambda: SimpleNamespace(agent=SimpleNamespace(
        decision_model="light", answer_model="strong", max_turn_tokens=budget, turn_budget_flag="token_budget")))


def _state(token_in: int, token_out: int = 0) -> dict:
    return {"messages": [HumanMessage(content="q")], "steps": [], "token_in": token_in, "token_out": token_out, "tenant_id": "t"}


def test_budget_exhausted_skips_model(monkeypatch):
    _settings(monkeypatch, budget=1000)
    fake = _FakeModel()
    monkeypatch.setattr(nodes, "_model", lambda role: fake)
    out = asyncio.run(nodes.agent_node(_state(600, 400), {"configurable": {"role": "admin"}}))
    assert fake.calls == 0
    assert out == {"stop_reason": "forced", "route": "chitchat", "degraded_flags": ["token_budget"]}


def test_budget_not_reached_calls_model(monkeypatch):
    _settings(monkeypatch, budget=1000)
    fake = _FakeModel()
    monkeypatch.setattr(nodes, "_model", lambda role: fake)
    out = asyncio.run(nodes.agent_node(_state(10, 5), {"configurable": {"role": "admin"}}))
    assert fake.calls == 1
    assert out["stop_reason"] == "final" and "degraded_flags" not in out and out["route"] == "chitchat"
    assert out["token_in"] == 10 and out["token_out"] == 5        # usage_metadata 为空按 0 累加
