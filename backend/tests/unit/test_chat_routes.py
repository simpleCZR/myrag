"""聊天接口里不出网、不连库的部分：入参、模型缺失、未知会话、Agent 的 SSE 事件顺序、挂起/批准、非流式合并。/chat 已切到 Agent（决策 A）。"""
import json
import uuid
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone

from app.core.config.settings import AgentHITLConfig

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import chat as chat_routes
from app.api.security import Principal, issue_token
from app.core.config.constants import ErrorCode, SSEEvent
from app.core.services import chat as chat_service

TOKEN = issue_token(Principal(user_id="u1", tenant_id="t1", role="readonly"))
MEMBER_TOKEN = issue_token(Principal(user_id="u1", tenant_id="t1", role="member"))    # B-perm-1：审批要 admin/member
KB = uuid.uuid4()
ADMIN_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")
PLAN = chat_service.TurnPlan(turn_id=uuid.uuid4(), session_id=uuid.uuid4(), trace_id="trace-1",
                             history=(("上一问", "上一答"),))


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(TenantContextMiddleware)
    install_error_handlers(app)
    app.include_router(chat_routes.router)
    return app


async def post(json: dict):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        return await client.post("/api/v1/chat", json=json,
                                 headers={"Authorization": f"Bearer {TOKEN}"})


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.split("\n\n"):
        if block.strip():
            head, data = block.split("\n")
            out.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


async def test_blank_query_is_40001():
    r = await post({"query": "   "})
    assert r.status_code == 400 and r.json()["data"] == {"field": "query"}


async def test_missing_query_is_40001():
    r = await post({"session_id": str(uuid.uuid4())})
    assert r.status_code == 400 and r.json()["code"] == 40001


async def test_unknown_session_is_40401(monkeypatch):
    async def _start(*args, **kwargs):
        raise chat_service.ChatError(ErrorCode.NOT_FOUND, "会话不存在")

    monkeypatch.setattr(chat_service, "start_turn", _start)
    monkeypatch.setattr(chat_routes.factory, "get_chat_model", lambda *a, **kw: object())   # 决策模型就位，才能走到开轮
    r = await post({"query": "问题", "session_id": str(uuid.uuid4())})
    assert r.status_code == 404 and r.json()["code"] == 40401


# ---- Agent 端点（§3.5.7）：真实 run_turn + 内存 saver，模型和落库换成假的 ----
import contextlib

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from app.core.agent import graph, nodes
from app.core.config.settings import AgentConfig, Settings
from app.core.mcp import tool_registry as registry
from app.core.services import agent_chat

try:
    from tests.unit.test_agent_nodes import ScriptedModel, SearchArgs
except ImportError:
    from test_agent_nodes import ScriptedModel, SearchArgs

TC, TCS = "tool" + "_call", "tool" + "_calls"        # 这两个字面量传输通道会吞，拆开拼


async def post_agent(payload: dict, path: str = "/api/v1/chat"):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        return await client.post(path, json=payload, headers={"Authorization": f"Bearer {TOKEN}"})


@pytest.fixture
def agent_wired(monkeypatch):
    """和 test_agent_chat 同一套假件；_saver 换成内存 saver，路由不用知道 saver 从哪来。"""
    registry.reset_for_test()
    settings = Settings(agent=AgentConfig(decision_model="light", answer_model="strong"))
    for module in (nodes, graph, agent_chat, chat_routes):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    models: dict = {}
    monkeypatch.setattr(nodes.factory, "get_chat_model", lambda role=None: models.get(role))   # 路由和节点共用这一个入口
    saved = {"memory": [], "run": []}

    def _persist(bucket):
        async def _f(tenant_id, state, *, error=None, spans=None):
            saved[bucket].append((tenant_id, dict(state), error))
        return _f

    monkeypatch.setattr(graph, "persist_turn", _persist("memory"))
    monkeypatch.setattr(agent_chat, "persist_turn", _persist("run"))

    @contextlib.asynccontextmanager
    async def _mem_saver(_checkpointer):
        yield InMemorySaver()

    monkeypatch.setattr(agent_chat, "_saver", _mem_saver)
    starts = []

    async def _start(*args, **kwargs):
        starts.append((args, kwargs))
        return PLAN

    monkeypatch.setattr(chat_service, "start_turn", _start)

    async def _kb(_kb_id):
        return KB, "kb", "fake-v1"

    monkeypatch.setattr(chat_routes, "kb_owned", _kb)

    async def fake_search(query: str, kb_id: str = "") -> str:
        return f"命中:{query}"

    registry.register_structured("knowledge_search", "检索", SearchArgs, coroutine=fake_search, side_effect=False)
    return SimpleNamespace(models=models, saved=saved, starts=starts)


def _loop_models(w):
    w.models["light"] = ScriptedModel(script=[{TCS: [{"name": "knowledge_search", "args": {"query": "q", "kb_id": "k"}}]},
                                              {"content": "done"}])
    w.models["strong"] = ScriptedModel(script=[{"content": "正式"}])


async def test_agent_stream_events_and_role(agent_wired):
    class AdminArgs(BaseModel):
        pass

    async def noop() -> str:
        return "ok"

    registry.register_structured("admin_only", "管理", AdminArgs, coroutine=noop, side_effect=False, roles=("admin",))
    w = agent_wired
    _loop_models(w)
    r = await post_agent({"query": "问题"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.content.decode("utf-8"))
    assert [name for name, _ in events] == ["step", TC, "step", "tool_result", "token", "turn_end"]
    assert events[4][1] == {"text": "正式"}
    assert "knowledge_search" in w.models["light"].bound and "admin_only" not in w.models["light"].bound   # 路由把 principal.role 传下去了
    assert w.starts[0][0] == ("t1",) and w.starts[0][1]["query"] == "问题"
    assert len(w.saved["memory"]) == 1 and w.saved["run"] == []            # 正常收尾：memory_node 落库，run_turn 不重复


async def test_agent_write_tool_suspends_without_turn_end(agent_wired):
    class DangerArgs(BaseModel):
        target: str = ""

    async def danger(target: str = "") -> str:
        return "x"

    registry.register_structured("danger", "删除", DangerArgs, coroutine=danger, side_effect=True)
    w = agent_wired
    w.models["light"] = ScriptedModel(script=[{TCS: [{"name": "danger", "args": {"target": "x"}}]}])
    r = await post_agent({"query": "问题"})
    assert r.status_code == 200
    events = parse_sse(r.content.decode("utf-8"))
    assert [name for name, _ in events] == ["step", TC, "step", "interrupt"]    # 等人批准：没有 turn_end
    assert events[-1][1]["name"] == "danger" and "T" in events[-1][1]["expires_at"]
    assert len(w.saved["run"]) == 1 and w.saved["memory"] == []


async def test_agent_without_decision_model_is_50301(agent_wired):
    w = agent_wired
    w.models["light"] = None                                                   # 决策模型没配，也没配 strong 可借用
    r = await post_agent({"query": "问题"})
    assert r.status_code == 503 and r.json()["code"] == 50301
    assert w.starts == []                                                      # 流前拒绝：不开轮


async def test_agent_non_stream_returns_merged_json(agent_wired):
    w = agent_wired
    _loop_models(w)
    r = await post_agent({"query": "问题", "stream": False})
    assert r.status_code == 200
    data = r.json()["data"]
    assert data["answer"] == "正式" and "interrupt" not in data
    assert [e["event"] for e in data["process"]] == ["step", TC, "step", "tool_result"]
    assert data["turn_id"] == str(PLAN.turn_id)


# ---- 批准/拒绝（§3.5.5）：同一个 InMemorySaver 跨两条流 ----
from app.core.db.models import TurnStatus


async def _suspend(w, monkeypatch, saver):
    """跑一条挂在写工具上的流：thread_id 里的 turn/session 就是 checkpoint 的键。"""
    class DangerArgs(BaseModel):
        target: str = ""

    async def danger(target: str = "") -> str:
        return f"已删除:{target}"

    registry.register_structured("danger", "删除", DangerArgs, coroutine=danger, side_effect=True)

    @contextlib.asynccontextmanager
    async def _shared(_checkpointer):
        yield saver

    monkeypatch.setattr(agent_chat, "_saver", _shared)
    w.models["light"] = ScriptedModel(script=[{TCS: [{"name": "danger", "args": {"target": "x"}}]}])
    r = await post_agent({"query": "问题"})
    assert r.status_code == 200
    events = parse_sse(r.content.decode("utf-8"))
    assert [name for name, _ in events] == ["step", TC, "step", "interrupt"]
    approved = []

    async def _begin(tenant_id, turn_id, *, user_id, approve, comment=None, is_admin=False):
        approved.append((tenant_id, turn_id, approve, comment))
        return chat_service.TurnPlan(turn_id, PLAN.session_id, "", ())

    monkeypatch.setattr(agent_chat, "begin_approval", _begin)
    w.models["light"] = ScriptedModel(script=[{"content": "done"}])
    w.models["strong"] = ScriptedModel(script=[{"content": "正式"}])


async def post_approve(turn_id, payload: dict):
    url = f"/api/v1/chat/{turn_id}/approve"
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        return await client.post(url, json=payload, headers={"Authorization": f"Bearer {MEMBER_TOKEN}"})


async def test_approve_resumes_from_checkpoint_and_runs_tool(agent_wired, monkeypatch):
    w = agent_wired
    await _suspend(w, monkeypatch, InMemorySaver())
    r = await post_approve(PLAN.turn_id, {"approve": True, "comment": "可以"})
    assert r.status_code == 200
    events = parse_sse(r.content.decode("utf-8"))
    assert [name for name, _ in events] == ["tool_result", "token", "turn_end"]      # 恢复流不发 step(0)
    assert events[0][1]["status"] == "ok" and events[0][1]["preview"] == "已删除:x"
    assert events[1][1] == {"text": "正式"}
    assert w.saved["memory"][0][1]["route"] == "agent" and len(w.saved["run"]) == 1    # 恢复后由 memory_node 落库；挂起那次不重复


async def test_reject_skips_tool_and_tells_model(agent_wired, monkeypatch):
    w = agent_wired
    await _suspend(w, monkeypatch, InMemorySaver())
    r = await post_approve(PLAN.turn_id, {"approve": False})
    assert r.status_code == 200
    events = parse_sse(r.content.decode("utf-8"))
    assert [name for name, _ in events] == ["tool_result", "token", "turn_end"]
    assert events[0][1]["status"] == "skipped" and "拒绝" in events[0][1]["preview"]
    assert w.saved["memory"][0][1]["steps"][-1]["error"].startswith("用户拒绝执行")   # 审计里要能看出为什么 skipped
    assert events[1][1] == {"text": "正式"}


async def test_approve_when_not_waiting_is_40902(agent_wired, monkeypatch):
    async def _begin(*args, **kwargs):
        raise chat_service.ChatError(ErrorCode.NOT_AWAITING_APPROVAL, "该轮不在等待审批")

    monkeypatch.setattr(agent_chat, "begin_approval", _begin)
    r = await post_approve(PLAN.turn_id, {"approve": True})
    assert r.status_code == 409 and r.json()["code"] == 40902


async def test_begin_approval_checks_status_and_writes_audit(monkeypatch):
    row = SimpleNamespace(session_id=PLAN.session_id, status=TurnStatus.waiting_user)
    added, executed = [], []
    since = {"v": None}            # 第二次 execute 的返回：挂起那一步的 started_at（None = 没记录到，未到期）

    class _Session:
        async def flush(self):
            pass
        n = 0                   # 每个会话自己的调用序：0 锁行查状态；1 挂起那一步 started_at；2 翻 running

        async def execute(self, stmt):
            executed.append(stmt)
            kind, self.n = self.n % 3, self.n + 1
            return (SimpleNamespace(first=lambda: row) if kind == 0
                    else SimpleNamespace(scalar=lambda: since["v"]) if kind == 1 else SimpleNamespace())

        def add(self, obj):
            added.append(obj)

    @contextlib.asynccontextmanager
    async def _scope(_tenant):
        yield _Session()

    monkeypatch.setattr(agent_chat, "session_scope", _scope)
    settings = Settings(agent=AgentConfig(hitl=AgentHITLConfig(timeout_seconds=300)))   # 不依赖环境里的配置
    monkeypatch.setattr(agent_chat, "get_settings", lambda: settings)
    plan = await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=ADMIN_ID, is_admin=True, approve=True, comment="可以")
    assert plan == chat_service.TurnPlan(PLAN.turn_id, PLAN.session_id, "", ())
    assert str(executed[2]).startswith("UPDATE turns")      # 先翻 running 再恢复图（§3.6）
    assert added[0].action == "approve" and added[0].target == str(PLAN.turn_id)
    assert added[0].detail == {"approve": True, "comment": "可以", "session_id": str(PLAN.session_id)}
    row.status = TurnStatus.completed
    with pytest.raises(chat_service.ChatError) as e:
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=ADMIN_ID, is_admin=True, approve=True)
    assert e.value.code == ErrorCode.NOT_AWAITING_APPROVAL and len(added) == 1   # 不在等待：不记审计
    row = SimpleNamespace(session_id=PLAN.session_id, status=TurnStatus.waiting_user)
    since["v"] = datetime.now(timezone.utc) - timedelta(seconds=1000)
    before = len(executed)
    with pytest.raises(chat_service.ChatError) as e:                # 晚到的批准：按超时拒绝，不翻 running、不记审计
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=ADMIN_ID, is_admin=True, approve=True)
    assert e.value.code == ErrorCode.NOT_AWAITING_APPROVAL and len(executed) - before == 2 and len(added) == 1
    before = len(executed)
    plan = await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=ADMIN_ID, is_admin=True, approve=False)   # 人工拒绝不受超时限制
    assert added[-1].action == "deny" and len(executed) - before == 3
    row = None
    with pytest.raises(chat_service.ChatError) as e:
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=ADMIN_ID, is_admin=True, approve=False)
    assert e.value.code == ErrorCode.NOT_FOUND


async def test_agent_alias_still_routes(agent_wired):
    _loop_models(agent_wired)
    r = await post_agent({"query": "问题", "stream": False}, path="/api/v1/chat/agent")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data["answer"] == "正式" and data["turn_id"] == str(PLAN.turn_id)

async def test_approve_rejects_readonly_before_service(monkeypatch):
    """B-perm-1 路由闸门：readonly 带着合法 token 也不能批准，且根本不会进入 begin_approval。"""
    called = []

    async def _begin(*a, **kw):
        called.append(kw)
        raise AssertionError("readonly 不应进入 begin_approval")

    monkeypatch.setattr(agent_chat, "begin_approval", _begin)
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        r = await client.post(f"/api/v1/chat/{PLAN.turn_id}/approve", json={"approve": True}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 403 and not called


async def test_begin_approval_requires_session_owner_unless_admin(monkeypatch):
    """B-perm-1 所有权：非 admin 只能批自己会话里的轮次（与 start_turn 的规则一致：所有者为空的会话只有 admin 能批）。"""
    row = SimpleNamespace(session_id=PLAN.session_id, status=TurnStatus.waiting_user)
    owner = {"id": uuid.UUID("00000000-0000-0000-0000-000000000002")}
    me, other = uuid.UUID("00000000-0000-0000-0000-000000000003"), uuid.UUID("00000000-0000-0000-0000-000000000004")
    added = []

    class _Session:
        async def flush(self):
            pass
        async def execute(self, stmt):
            text = str(stmt)
            if "started_at" in text:    # since（挂起步的 started_at）
                return SimpleNamespace(scalar=lambda: None)
            if "FOR UPDATE" in text:    # 锁行（turns ... FOR UPDATE）
                return SimpleNamespace(first=lambda: row)
            if "user_id" in text:    # 所有权查询（SELECT ... user_id ...）
                return SimpleNamespace(scalar_one_or_none=lambda: owner["id"])
            return SimpleNamespace()    # UPDATE turns SET status=...

        def add(self, obj):
            added.append(obj)

    @contextlib.asynccontextmanager
    async def _scope(_tenant):
        yield _Session()

    monkeypatch.setattr(agent_chat, "session_scope", _scope)
    monkeypatch.setattr(agent_chat, "get_settings", lambda: Settings(agent=AgentConfig(hitl=AgentHITLConfig(timeout_seconds=300))))

    with pytest.raises(chat_service.ChatError) as e:    # 别人的会话
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=me, approve=True)
    assert e.value.code == ErrorCode.NOT_FOUND and not added
    owner["id"] = None    # 所有者为空的会话
    with pytest.raises(chat_service.ChatError) as e:
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=me, approve=True)
    assert e.value.code == ErrorCode.NOT_FOUND
    owner["id"] = other
    with pytest.raises(chat_service.ChatError) as e:    # token 里的 sub 不是 UUID
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=None, approve=True)
    assert e.value.code == ErrorCode.NOT_FOUND
    plan = await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=other, approve=True)    # 会话所有者
    assert plan.turn_id == PLAN.turn_id and added[-1].action == "approve"
    owner["id"] = None
    plan = await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=None, is_admin=True, approve=True)    # admin 可批任何会话
    assert plan.session_id == PLAN.session_id