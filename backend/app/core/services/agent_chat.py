"""Agent 轮次编排（§3.5.1 / §3.5.6 / §3.5.7，3d-4b）：一轮 = 一个 AsyncPostgresSaver + 编译图 + astream。

事件来源：updates → Translator；messages 只取作答步的增量进 token（决策步的内容先缓冲，看到最后一条 AI 消息带
"tool_calls" 就丢弃）。节点不发 custom 事件，这一路不接。
落库分工：正常收尾由 memory_node 的 persist_turn 落库，这里不重复；挂起 / 轮墙钟超时 / 不可恢复异常 / 客户端断开时
memory_node 不跑，由这里落库（asyncio.shield，断开也存）。
线程 id = {tenant_id}:{session_id}:{turn_id}（§3.5.6），只在这里拼；API 层和节点不接触 saver。"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.core.agent.graph import build_graph
from app.core.agent.persist import persist_turn
from app.core.agent.translator import Translator
from app.core.config.constants import ErrorCode, SSEEvent
from app.core.config.settings import get_settings
from app.core.db import session_scope
from app.core.db.models import AuditLog, ChatSession, StopReason, ToolCall, ToolCallStatus, Turn, TurnStatus
from app.core.services.chat import ChatError, TurnPlan

logger = logging.getLogger(__name__)

STREAM_MODES = ["updates", "messages"]      # custom 不接：节点没用 get_stream_writer
TURN_TIMEOUT = "turn_timeout"               # 墙钟触顶进 degraded_flags 的标签


class _WallClock(Exception):
    """轮墙钟到了。用私有名区分：节点里的 TimeoutError 不是墙钟。"""


def _close_running_steps(state: dict, status: str, reason: str) -> None:
    """非正常出口：还停在 running 的工具步收口（墙钟 → skipped；异常/取消 → failed）。
    approve 挂起那条路不走这里：它的 running 步要原样留给恢复流。"""
    for s in state.get("steps") or ():
        if s.get("status") == ToolCallStatus.running:
            s.update(status=status, result=None, error=reason)


def thread_id_for(tenant_id: str, session_id, turn_id) -> str:
    return f"{tenant_id}:{session_id}:{turn_id}"


def psycopg_url() -> str:
    """saver 用应用账号（rag_app）和 psycopg 协议；不碰 migration_url。"""
    return get_settings().database.url.replace("+asyncpg", "")


def _event(name: str, data: dict) -> dict:
    return {"event": name, "data": data}


def _turn_end(plan: TurnPlan, state: dict) -> dict:
    """turn_end 的九个键（§2.4）：steps 是步数，tools_used 是本轮调过的工具名（去重排序）。
    stop_reason / route 给前端区分正常结束 / 触顶 / 失败；一步都没跑时 steps=0、tools_used=[]。"""
    steps = state.get("steps") or []
    return _event(SSEEvent.TURN_END, {
        "turn_id": str(plan.turn_id), "session_id": str(plan.session_id),
        "token_in": state.get("token_in", 0), "token_out": state.get("token_out", 0),
        "steps": len(steps), "tools_used": sorted({s.get("name", "") for s in steps}),
        "stop_reason": state.get("stop_reason"), "route": state.get("route")})


def _expires_at() -> str:
    seconds = get_settings().agent.hitl.timeout_seconds
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


@contextlib.asynccontextmanager
async def _saver(checkpointer: BaseCheckpointSaver | None) -> AsyncIterator[BaseCheckpointSaver]:
    if checkpointer is not None:
        yield checkpointer
        return
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver     # 延迟导入：单测不装 PG 也能跑
    async with AsyncPostgresSaver.from_conn_string(psycopg_url()) as saver:
        yield saver


async def _close(iterator) -> None:
    """停掉还没跑完的 astream（超时/异常后）：关生成器。已经结束的关了也无害。"""
    if iterator is not None:
        await iterator.aclose()


class _Run:
    """一轮的执行体：持有编译图和 config，负责把 astream 转成事件并随时能取回当前 state。"""

    def __init__(self, plan: TurnPlan, saver: BaseCheckpointSaver, *, tenant_id: str, role: str,
                 query: str, history: tuple[tuple[str, str], ...]) -> None:
        cfg = get_settings().agent
        self.plan = plan
        self.translator = Translator(max_steps=cfg.max_steps)
        self.graph = build_graph(saver)
        self.config = {"recursion_limit": cfg.recursion_limit, "configurable": {
            "thread_id": thread_id_for(tenant_id, plan.session_id, plan.turn_id), "role": role}}
        self.input = {"turn_id": str(plan.turn_id), "session_id": str(plan.session_id), "tenant_id": tenant_id,
                       "trace_id": plan.trace_id, "query": query, "history": list(history)}
        self.state: dict = {}
        self.interrupted = False

    async def refresh(self) -> dict:
        """从 checkpoint 取当前全量 state（挂起/中断时 memory_node 没跑，落库要用它）。必须在 saver 还开着时调。"""
        snapshot = await self.graph.aget_state(self.config)
        self.state = dict(snapshot.values)
        self.interrupted = any(task.interrupts for task in snapshot.tasks)   # __interrupt__ 不在 values 里，看任务的中断记录
        return self.state

    async def events(self, resume: str | None = None) -> AsyncIterator[dict]:
        pending: list[str] = []          # 当前 agent 步的文本增量：决策步丢弃，作答步转 token
        async for mode, chunk in self.graph.astream(Command(resume=resume) if resume else self.input, self.config, stream_mode=STREAM_MODES):
            if mode == "messages":
                message, metadata = chunk
                if metadata.get("langgraph_node") == "agent" and isinstance(message, AIMessageChunk) and message.content:
                    pending.append(message.content if isinstance(message.content, str) else str(message.content))
                continue
            if "__interrupt__" in chunk:                  # approve_node 挂起：后面不再有节点更新
                for item in chunk["__interrupt__"]:
                    data = self.translator.on_interrupt(item.value)
                    data["data"]["expires_at"] = _expires_at()
                    yield data
                continue
            for node, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                for out in self.translator.on_update(node, update):     # 翻译器返回 list，逐个发
                    yield out
                if node == "agent":
                    messages = update.get("messages") or []
                    if messages and not getattr(messages[-1], "tool_calls", None):      # 作答步
                        text = messages[-1].content if len(messages) > 1 else "".join(pending)
                        if text:                                                       # 两条 AI 消息 = answer_model 作答：只取最终回答，不带草稿
                            yield _event(SSEEvent.TOKEN, {"text": text if isinstance(text, str) else str(text)})
                    pending.clear()


async def run_turn(plan: TurnPlan, *, tenant_id: str, role: str, query: str,
                   checkpointer: BaseCheckpointSaver | None = None,
                   resume: str | None = None) -> AsyncIterator[dict]:
    """一轮 Agent 的事件流：step → ["tool_call" → step → tool_result]* → token… → turn_end；
    写工具挂起止于 interrupt；墙钟触顶 → degraded + turn_end；不可恢复异常 → error(50004) + turn_end。
    整轮都在 _saver 的上下文里：取 state 要用 saver 的连接，所以落库也在里面做完。"""
    cfg = get_settings().agent
    run: _Run | None = None
    iterator = None
    done = False                  # 终态已落库并已发 turn_end，或挂起已落库
    async with _saver(checkpointer) as saver:
        try:
            run = _Run(plan, saver, tenant_id=tenant_id, role=role, query=query, history=plan.history)
            if resume is None:                                             # 恢复流接在前一条流后面，不发 step(0)
                yield _event(SSEEvent.STEP, {"index": 0, "max_steps": cfg.max_steps})
            deadline = asyncio.get_running_loop().time() + cfg.turn_timeout_seconds
            iterator = run.events(resume)
            timed_out, failure = False, None
            try:
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise _WallClock
                    yield await asyncio.wait_for(iterator.__anext__(), remaining)
            except StopAsyncIteration:                      # 流正常结束（StopAsyncIteration 是 Exception 子类，必须排在前面）
                pass
            except (_WallClock, asyncio.TimeoutError):     # 轮墙钟（§3.5.3）：强制收尾，不是故障
                timed_out = True
            except Exception as e:                         # noqa: BLE001 —— GraphRecursionError / ModelUnavailable / 其它：不可恢复，整轮 failed
                failure = e
            await _close(iterator)
            state = await run.refresh()
            if timed_out:
                state["stop_reason"] = StopReason.forced.value
                state["degraded_flags"] = list(state.get("degraded_flags") or []) + [TURN_TIMEOUT]
                _close_running_steps(state, "skipped", "轮次超过墙钟被强制收尾，该调用未执行完")
                await asyncio.shield(persist_turn(tenant_id, state))
                done = True
                yield _event(SSEEvent.DEGRADED, {"reason": TURN_TIMEOUT, "fallback": "forced_answer"})
                for c in state.get("citations") or ():          # 引用（§2.4）：落库的 state 里有一份，这里发给前端
                    yield _event(SSEEvent.CITATION, c)
                yield _turn_end(plan, state)
            elif failure is not None:
                state["stop_reason"] = StopReason.failed.value
                _close_running_steps(state, "failed", f"轮次异常中止: {type(failure).__name__}")
                await asyncio.shield(persist_turn(tenant_id, state, error=f"{type(failure).__name__}: {failure}"))
                done = True
                logger.error("agent turn aborted turn=%s: %r", plan.turn_id, failure,
                             exc_info=True)                         # %r + 栈：空消息的异常也能看出类型和出处
                yield _event(SSEEvent.ERROR, {"code": ErrorCode.AGENT_TURN_ABORTED, "message": "本轮执行中止，请重试"})
                yield _turn_end(plan, state)
            elif run.interrupted:                          # 写工具挂起：等人批准，不发 turn_end
                state.setdefault("stop_reason", StopReason.interrupted.value)
                await asyncio.shield(persist_turn(tenant_id, state))    # → turns.status = waiting_user
                done = True
            else:                                           # 正常跑完：memory_node 已落库，这里不重复
                done = True
                for c in state.get("citations") or ():          # 引用（§2.4）：落库的 state 里有一份，这里发给前端
                    yield _event(SSEEvent.CITATION, c)
                yield _turn_end(plan, state)
        finally:
            if run is not None and not done:               # 客户端断开 / 被取消：没到终态，补落库
                exc = sys.exc_info()[0]
                await _close(iterator)
                state = await run.refresh()
                for key in ("turn_id", "session_id", "trace_id"):   # 图没跑过（step(0) 后就断开）时 checkpoint 为空，id 从本轮输入补
                    state.setdefault(key, run.input[key])
                state["stop_reason"] = (StopReason.cancelled.value
                                        if exc in (GeneratorExit, asyncio.CancelledError, KeyboardInterrupt)
                                        else StopReason.failed.value)
                _cancelled = exc in (GeneratorExit, asyncio.CancelledError, KeyboardInterrupt)
                _close_running_steps(state, "skipped" if _cancelled else "failed",
                                              "客户端断开，轮次取消" if _cancelled else f"轮次异常中止: {type(exc).__name__}")
                await asyncio.shield(persist_turn(tenant_id, state))


RESUME_APPROVE, RESUME_REJECT, RESUME_TIMEOUT = "approve", "reject", "timeout"   # approve_node 只认 approve；reject / timeout 都记 skipped，文本不同

async def begin_approval(tenant_id: str, turn_id, *, user_id, approve: bool,
    comment: str | None = None, is_admin: bool = False) -> TurnPlan:
    """批准/拒绝的前置（§3.5.5）：这一轮必须属于本租户且 status=waiting_user，否则 40401 / 40902；非 admin 还必须是该会话的所有者，否则同样 40401。
    人在这里做了决定：先记 audit_logs 再恢复图，之后流里出什么问题都不回滚这条。
    恢复流不重新开轮——历史、trace、steps 都在 checkpoint 里，TurnPlan 只用来拼 thread_id。"""
    async with session_scope(tenant_id) as session:
        row = (await session.execute(
            select(Turn.session_id, Turn.status).where(Turn.id == turn_id).with_for_update())).first()   # 锁行：人工批准与超时扫描只能一个赢
        if row is None:                                   # RLS：别的租户的轮次查不到，按不存在返回
            raise ChatError(ErrorCode.NOT_FOUND, f"轮次不存在: {turn_id}")
        if row.status != TurnStatus.waiting_user:
            raise ChatError(ErrorCode.NOT_AWAITING_APPROVAL, "该轮不在等待审批")
        if not is_admin:    # B-perm-1：只能批自己会话里的轮次；admin 可批全租户，与 start_turn 的规则一致
            owner = (await session.execute(
                select(ChatSession.user_id).where(ChatSession.id == row.session_id))).scalar_one_or_none()
            if user_id is None or owner is None or owner != user_id:
                raise ChatError(ErrorCode.NOT_FOUND, f"轮次不存在: {turn_id}")
        since = (await session.execute(          # 等待起点 = 挂起那一步 started_at（running 步）
            select(func.min(ToolCall.started_at)).where(
                ToolCall.turn_id == turn_id, ToolCall.status == ToolCallStatus.running))).scalar()
        if approve and since is not None and since < datetime.now(timezone.utc) - timedelta(seconds=get_settings().agent.hitl.timeout_seconds):
            raise ChatError(ErrorCode.NOT_AWAITING_APPROVAL, "审批已超时，按拒绝处理")   # 扫描器（approval_timeout）一分钟内按超时收尾
        await session.execute(update(Turn).where(Turn.id == turn_id).values(status=TurnStatus.running))  # §3.6：waiting_user → running，再恢复图
        session.add(AuditLog(tenant_id=tenant_id, user_id=user_id, action="approve" if approve else "deny",
                             target=str(turn_id),
                             detail={"approve": approve, "comment": comment or "", "session_id": str(row.session_id)}))
        try:  # 审计外键：令牌指向已删除/不存在的用户时，不能让 fk_audit_logs_user_id_users 变成 500
            await session.flush()
        except IntegrityError:
            raise ChatError(ErrorCode.UNAUTHENTICATED, "用户不存在或已删除") from None
    return TurnPlan(turn_id, row.session_id, "", ())
