"""run_turn（3d-4b）：InMemorySaver + 脚本化假模型，两个 persist_turn 都换成记录器，不碰 DB。
覆盖：只读闭环的事件顺序与落库分工、写工具挂起、模型未配置 → failed(50004)、墙钟触顶 → forced、线程 id 形状。"""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from app.core.agent import graph, nodes
from app.core.config.constants import ErrorCode
from app.core.config.settings import AgentConfig, Settings
from app.core.db.models import StopReason, ToolCallStatus
from app.core.mcp import tool_registry as registry
from app.core.services import agent_chat
from app.core.services.chat import TurnPlan

try:
    from tests.unit.test_agent_nodes import ScriptedModel, SearchArgs
except ImportError:
    from test_agent_nodes import ScriptedModel, SearchArgs

TID = "00000000-0000-0000-0000-000000000001"
PLAN = TurnPlan(turn_id=TID, session_id=TID, trace_id="tr1", history=(("q0", "a0"),))
QUERY = "q"


@pytest.fixture
def env(monkeypatch):
    registry.reset_for_test()
    settings = Settings(agent=AgentConfig(decision_model="light", answer_model="strong", node_timeout_seconds=1))
    for module in (nodes, graph, agent_chat):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    models: dict = {}
    monkeypatch.setattr(nodes.factory, "get_chat_model", lambda role=None: models.get(role))
    memory_saved, run_saved = [], []

    async def memory_persist(tenant_id, state, *, error=None, spans=None):
        memory_saved.append((tenant_id, dict(state), error))

    async def run_persist(tenant_id, state, *, error=None, spans=None):
        run_saved.append((tenant_id, dict(state), error))

    monkeypatch.setattr(graph, "persist_turn", memory_persist)
    monkeypatch.setattr(agent_chat, "persist_turn", run_persist)

    async def fake_search(query: str, kb_id: str = "") -> str:
        return f"命中:{query}"

    class DangerArgs(BaseModel):
        target: str = ""

    async def danger(target: str = "") -> str:
        return f"已删除:{target}"

    registry.register_structured("knowledge_search", "检索", SearchArgs, coroutine=fake_search, side_effect=False)
    registry.register_structured("danger", "删除", DangerArgs, coroutine=danger, side_effect=True)
    return models, memory_saved, run_saved, settings


async def _collect(saver=None):
    return [e async for e in agent_chat.run_turn(PLAN, tenant_id="t1", role="member", query=QUERY,
                                                 checkpointer=saver or InMemorySaver())]


def _names(events):
    return [e["event"] for e in events]


async def test_read_tool_loop_events_and_single_persist(env):
    models, memory_saved, run_saved, _ = env
    models["light"] = ScriptedModel(script=[{"tool_calls": [{"name": "knowledge_search", "args": {"query": "q", "kb_id": "k"}}]},
                                           {"content": "done"}])
    models["strong"] = ScriptedModel(script=[{"content": "正式"}])
    events = await _collect()
    assert _names(events) == ["step", "tool_call", "step", "tool_result", "token", "turn_end"]   # 最终作答不带 tool_calls，翻译器不再发 step
    assert events[4]["data"] == {"text": "正式"}                                   # 只发 answer_model 的回答，不带决策模型的草稿
    assert events[0]["data"] == {"index": 0, "max_steps": 5}                      # 首个事件先发 step
    assert events[1]["data"]["name"] == "knowledge_search" and events[1]["data"]["args_masked"] == {"query": "q", "kb_id": "k"}
    assert events[3]["data"]["status"] == ToolCallStatus.ok
    tail = events[-1]["data"]
    assert tail["turn_id"] == TID and set(tail) == {"turn_id", "session_id", "token_in", "token_out", "steps", "tools_used", "stop_reason", "route"}
    assert tail["steps"] == 1 and tail["tools_used"] == ["knowledge_search"] and tail["stop_reason"] == StopReason.final and tail["route"] == "rag"
    assert len(memory_saved) == 1 and memory_saved[0][1]["stop_reason"] == StopReason.final
    assert run_saved == []                                                        # 正常收尾只由 memory_node 落库


async def test_write_tool_suspends_with_interrupt_event(env):
    models, memory_saved, run_saved, settings = env
    models["light"] = ScriptedModel(script=[{"tool_calls": [{"name": "danger", "args": {"target": "x"}}]}])
    saver = InMemorySaver()
    events = await _collect(saver)
    assert _names(events) == ["step", "tool_call", "step", "interrupt"]
    assert events[-1]["data"]["name"] == "danger" and events[-1]["data"]["args_masked"] == {"target": "x"}
    assert "T" in events[-1]["data"]["expires_at"]                    # ISO 时间：等人批准的上限
    assert events[-1]["data"]["reason"] == "approval_required"
    assert len(run_saved) == 1 and run_saved[0][0] == "t1" and memory_saved == []
    assert run_saved[0][1]["stop_reason"] == StopReason.interrupted   # → turns.status = waiting_user
    thread = agent_chat.thread_id_for("t1", TID, TID)
    assert thread == f"t1:{TID}:{TID}"
    record = saver.get_tuple({"configurable": {"thread_id": thread}})               # 读 state 是编译后图的方法，不在 saver 上；get_tuple 返回 CheckpointTuple 具名元组
    assert record.checkpoint["channel_values"]["pending_approval"]["name"] == "danger"   # tool_node 写的 pending_approval 进了 checkpoint


async def test_model_unavailable_is_failed_50004(env):
    _, memory_saved, run_saved, _ = env                                            # 不配任何模型
    events = await _collect()
    assert _names(events) == ["step", "error", "turn_end"]
    assert events[1]["data"]["code"] == ErrorCode.AGENT_TURN_ABORTED
    assert len(run_saved) == 1 and run_saved[0][1]["stop_reason"] == StopReason.failed
    assert "ModelUnavailable" in run_saved[0][2] and memory_saved == []


async def test_turn_timeout_forces_finalize(env):
    models, memory_saved, run_saved, settings = env
    settings.agent.turn_timeout_seconds = 0                                     # 墙钟一到就停：图一步都没跑
    models["light"] = ScriptedModel(script=[{"tool_calls": [{"name": "knowledge_search", "args": {"query": "q", "kb_id": "k"}}]}])
    events = await _collect()
    assert _names(events) == ["step", "degraded", "turn_end"]
    assert events[1]["data"]["reason"] == agent_chat.TURN_TIMEOUT
    assert events[-1]["data"]["stop_reason"] == StopReason.forced and events[-1]["data"]["steps"] == 0   # 一步没跑：steps=0
    assert len(run_saved) == 1 and run_saved[0][1]["stop_reason"] == StopReason.forced
    assert agent_chat.TURN_TIMEOUT in run_saved[0][1]["degraded_flags"] and run_saved[0][2] is None   # 触顶不是故障
    assert memory_saved == []


def test_thread_id_has_tenant_session_turn():
    assert agent_chat.thread_id_for("acme", "s", "t").count(":") == 2
    assert agent_chat.psycopg_url().startswith("postgresql://")          # +asyncpg 已去掉，给 psycopg 用
