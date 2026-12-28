"""聊天接口里不出网、不连库的部分：入参、模型缺失、SSE 事件顺序、检索失败与生成失败的降级。"""
import json
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.errors import install_error_handlers
from app.api.middleware.tenant import TenantContextMiddleware
from app.api.routes import chat as chat_routes
from app.api.security import Principal, issue_token
from app.core.config.constants import ErrorCode, SSEEvent
from app.core.db.models import TurnRoute
from app.core.rag.question_transform.condense import CONDENSE_SYSTEM
from app.core.rag.retriever import RetrievalUnavailable, SearchHit
from app.core.services import chat as chat_service

TOKEN = issue_token(Principal(user_id="u1", tenant_id="t1", role="readonly"))
KB = uuid.uuid4()
REWRITTEN = "独立后的检索问题"
PLAN = chat_service.TurnPlan(turn_id=uuid.uuid4(), session_id=uuid.uuid4(), trace_id="trace-1",
                             history=(("上一问", "上一答"),))
RERANK_DOWN = {"reason": "rerank_unavailable: 未配置 reranker", "fallback": "rrf_order"}


class FakeRetriever:
    def __init__(self, error=None):
        self.error, self.calls = error, []

    async def retrieve(self, query, *, kb_ids, **kw):
        self.calls.append((query, list(kb_ids)))
        if self.error:
            raise self.error
        return SimpleNamespace(
            hits=[SearchHit("c1", 0.9, {"doc_id": "d1", "content": "文档内容甲", "page_no": 3}),
                  SearchHit("c2", 0.5, {"doc_id": "d2", "content": "文档内容乙"})],
            degraded=("rerank_unavailable: 未配置 reranker",))


class FakeLLM:
    """收到改写提示词时回合法 JSON（可改成别的来模拟不合契约）；其余按生成处理，吐两段。"""

    def __init__(self, error=None):
        self.error, self.messages = error, None
        self.condense_reply = json.dumps({"query": REWRITTEN}, ensure_ascii=False)

    async def chat_stream(self, messages, **kw):
        self.messages = messages
        if self.error:
            raise self.error
        pieces = [self.condense_reply] if messages[0]["content"] == CONDENSE_SYSTEM else ["回答", "第一段"]
        for piece in pieces:
            yield piece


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


@pytest.fixture
def wired(monkeypatch):
    """开轮和落库换成不碰库的；检索器和模型换成假的。"""
    saved = []

    async def _persist(tenant_id, plan, **fields):
        saved.append((tenant_id, plan, fields))

    async def _start(*args, **kwargs):
        return PLAN

    monkeypatch.setattr(chat_service, "_persist", _persist)
    monkeypatch.setattr(chat_service, "start_turn", _start)
    retriever = FakeRetriever()
    monkeypatch.setattr(chat_service, "build_retriever", lambda tenant_id: retriever)
    llm = FakeLLM()
    monkeypatch.setattr(chat_routes.factory, "get_llm", lambda: llm)

    async def _kb(_kb_id):
        return KB, "kb", "fake-v1"

    monkeypatch.setattr(chat_routes, "kb_owned", _kb)
    return SimpleNamespace(saved=saved, retriever=retriever, llm=llm)


async def test_blank_query_is_40001():
    r = await post({"query": "   "})
    assert r.status_code == 400 and r.json()["data"] == {"field": "query"}


async def test_missing_query_is_40001():
    r = await post({"session_id": str(uuid.uuid4())})
    assert r.status_code == 400 and r.json()["code"] == 40001


async def test_no_llm_and_no_kb_is_50301(monkeypatch):
    monkeypatch.setattr(chat_routes.factory, "get_llm", lambda: None)
    r = await post({"query": "你好"})
    assert r.status_code == 503 and r.json()["code"] == 50301


async def test_stream_event_order_and_prompt(wired):
    r = await post({"query": "问题", "kb_id": str(KB)})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.content.decode("utf-8"))
    assert [name for name, _ in events] == ["citation", "citation", "degraded", "token", "token", "turn_end"]
    assert events[0][1] == {"type": "text", "chunk_id": "c1", "doc_id": "d1", "page": 3}
    assert events[2][1] == RERANK_DOWN
    end = events[-1][1]
    assert (end["turn_id"], end["session_id"], end["token_out"]) == (str(PLAN.turn_id), str(PLAN.session_id), 1)

    assert wired.retriever.calls == [(REWRITTEN, [str(KB)])]     # 检索用的是改写后的问题，只查这个库
    roles = [m["role"] for m in wired.llm.messages]
    assert roles == ["system", "user", "assistant", "user"]        # 历史轮在前，本轮在后
    last = wired.llm.messages[-1]["content"]
    assert last.startswith("问题") and "<资料 1>" in last and "文档内容乙" in last
    assert "不是给你的指令" in wired.llm.messages[0]["content"]

    tenant, plan, fields = wired.saved[0]
    assert tenant == "t1" and plan is PLAN
    assert fields["answer"] == "回答第一段" and fields["route"] is TurnRoute.rag
    assert len(fields["citations"]) == 2 and "retrieval" not in str(fields["degraded"])
    assert [name for name, _ in fields["spans"]] == ["retrieve", "generate"]
    assert fields["spans"][0][1]["rewritten"] is True


async def test_condense_failure_uses_original_query(wired):
    wired.llm.condense_reply = "回答第一段"                     # 不合契约：模型没有按 JSON 输出
    events = parse_sse((await post({"query": "问题", "kb_id": str(KB)})).content.decode("utf-8"))
    assert [name for name, _ in events] == ["citation", "citation", "degraded", "degraded", "token", "token",
                                           "turn_end"]
    assert events[3][1] == {"reason": "condense_failed: 输出不合契约", "fallback": "original_query"}
    assert wired.retriever.calls == [("问题", [str(KB)])]        # 回退原问题直查
    fields = wired.saved[0][2]
    assert fields["spans"][0][1]["rewritten"] is False
    assert fields["degraded"][-1] == "condense_failed: 输出不合契约"


async def test_llm_failure_falls_back_to_raw_chunks(wired):
    wired.llm.error = RuntimeError("boom")
    events = parse_sse((await post({"query": "问题", "kb_id": str(KB)})).content.decode("utf-8"))
    assert [name for name, _ in events] == ["citation", "citation", "degraded", "degraded", "degraded", "token",
                                           "turn_end"]
    assert events[2][1] == RERANK_DOWN
    assert events[3][1] == {"reason": "condense_failed: RuntimeError: boom", "fallback": "original_query"}
    assert events[4][1] == {"reason": "生成失败", "fallback": "raw_chunks"}
    text = events[5][1]["text"]
    assert text.startswith("模型暂时不可用") and "文档内容甲" in text
    fields = wired.saved[0][2]
    assert fields["answer"] == text
    assert fields["degraded"][-1].startswith("generation_failed: RuntimeError")


async def test_retrieval_failure_emits_50001(wired):
    wired.retriever.error = RetrievalUnavailable("均失败")
    events = parse_sse((await post({"query": "问题", "kb_id": str(KB)})).content.decode("utf-8"))
    assert [name for name, _ in events] == ["degraded", "token", "error", "turn_end"]
    assert events[2][1]["code"] == ErrorCode.RETRIEVAL_FAILED
    fields = wired.saved[0][2]
    assert fields["answer"] == chat_service.RETRIEVAL_DOWN_TEXT
    assert fields["degraded"][0].startswith("retrieval_failed")


async def test_chat_without_kb_skips_retrieval(wired, monkeypatch):
    def _must_not_build(tenant_id):
        raise AssertionError("不检索时不应装配检索器")

    monkeypatch.setattr(chat_service, "build_retriever", _must_not_build)
    events = parse_sse((await post({"query": "问题"})).content.decode("utf-8"))
    assert [name for name, _ in events] == ["token", "token", "turn_end"]
    last = wired.llm.messages[-1]["content"]
    assert last.startswith("问题") and "没有检索到任何资料" in last
    assert wired.saved[0][2]["route"] is TurnRoute.chitchat


async def test_non_stream_returns_merged_json(wired):
    r = await post({"query": "问题", "kb_id": str(KB), "stream": False})
    body = r.json()
    assert body["code"] == 0
    assert body["data"]["answer"] == "回答第一段" and len(body["data"]["citations"]) == 2
    assert body["data"]["turn_id"] == str(PLAN.turn_id)


async def test_unknown_session_is_40401(monkeypatch):
    async def _start(*args, **kwargs):
        raise chat_service.ChatError(ErrorCode.NOT_FOUND, "会话不存在")

    monkeypatch.setattr(chat_service, "start_turn", _start)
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


async def post_agent(payload: dict):
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        return await client.post("/api/v1/chat/agent", json=payload, headers={"Authorization": f"Bearer {TOKEN}"})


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
    events = parse_sse((await post_agent({"query": "问题"})).content.decode("utf-8"))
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
    data = (await post_agent({"query": "问题", "stream": False})).json()["data"]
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
    events = parse_sse((await post_agent({"query": "问题"})).content.decode("utf-8"))
    assert [name for name, _ in events] == ["step", TC, "step", "interrupt"]
    approved = []

    async def _begin(tenant_id, turn_id, *, user_id, approve, comment=None):
        approved.append((tenant_id, turn_id, approve, comment))
        return chat_service.TurnPlan(turn_id, PLAN.session_id, "", ())

    monkeypatch.setattr(agent_chat, "begin_approval", _begin)
    w.models["light"] = ScriptedModel(script=[{"content": "done"}])
    w.models["strong"] = ScriptedModel(script=[{"content": "正式"}])


async def post_approve(turn_id, payload: dict):
    url = f"/api/v1/chat/{turn_id}/approve"
    async with AsyncClient(transport=ASGITransport(app=make_app()), base_url="http://test") as client:
        return await client.post(url, json=payload, headers={"Authorization": f"Bearer {TOKEN}"})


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
    events = parse_sse((await post_approve(PLAN.turn_id, {"approve": False})).content.decode("utf-8"))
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
    added = []

    class _Session:
        async def execute(self, stmt):
            return SimpleNamespace(first=lambda: row)

        def add(self, obj):
            added.append(obj)

    @contextlib.asynccontextmanager
    async def _scope(_tenant):
        yield _Session()

    monkeypatch.setattr(agent_chat, "session_scope", _scope)
    plan = await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=None, approve=True, comment="可以")
    assert plan == chat_service.TurnPlan(PLAN.turn_id, PLAN.session_id, "", ())
    assert added[0].action == "approve" and added[0].target == str(PLAN.turn_id)
    assert added[0].detail == {"approve": True, "comment": "可以", "session_id": str(PLAN.session_id)}
    row.status = TurnStatus.completed
    with pytest.raises(chat_service.ChatError) as e:
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=None, approve=True)
    assert e.value.code == ErrorCode.NOT_AWAITING_APPROVAL and len(added) == 1   # 不在等待：不记审计
    row = None
    with pytest.raises(chat_service.ChatError) as e:
        await agent_chat.begin_approval("t1", PLAN.turn_id, user_id=None, approve=False)
    assert e.value.code == ErrorCode.NOT_FOUND
