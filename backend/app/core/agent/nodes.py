"""图节点（§3.5.1，9-1..9-5）：session → agent ⇄ tools → finalize。
节点只返回自己改的键：messages 有 add_messages reducer，返回增量；steps 等无 reducer 的键必须返回全量（§3.5.2）。
答案 = 最后一条 AIMessage.content（反问时是问题本身）。工具只来自 core/mcp/tool_registry，节点不认识具体工具（§3.5.4）。
token 流由 LangGraph 的 messages 流模式捕获，3d-4 的翻译器只转发作答步。"""
from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.core.db.tenant_ctx import clear_tenant, current_tenant, set_tenant
from app.core.agent.prompts import load_prompt
from app.core.agent.state import AgentState
from app.core.config.settings import get_settings
from app.core.db.models import StopReason, ToolCallStatus, TurnRoute
from app.core.mcp import tool_registry as registry
from app.core.mcp.builtin import AskUserRequested
from app.core.models import factory

logger = logging.getLogger(__name__)

ARGS_MASK_CHARS = 200          # args_masked：每个参数截到这个长度，审计够用，不落全文
STEP_RESULT_CHARS = 400      # step.result：工具输出截断给 tool_calls.result 用
FINALIZE_INSTRUCTION = "步数已用完。请根据已有信息直接作答，不要再调用工具；信息不足就明说。"
ANSWER_INSTRUCTION = "请基于以上工具结果给出最终回答，并引用出处。"
RAG_TOOLS = frozenset({"knowledge_search", "list_knowledge_bases"})   # 只读检索类：route 记 rag
STRUCTURED_TOOLS: frozenset[str] = frozenset({"table_query"})      # 结构化路线：route 记 structured


class ModelUnavailable(RuntimeError):
    """决策/作答模型未配置：没有降级路径。3d-4 按 error(50004) + stop_reason=failed 处理。"""


CITATION_MAX = 10          # 本轮引用上限；chunk_id 去重

def _merge_citations(existing: list[dict], hits: list[dict]) -> list[dict]:
    """state.citations 无 reducer，tool_node 每次返回全量：按 chunk_id 去重、截到 CITATION_MAX。"""
    seen = {c.get("chunk_id") for c in existing}
    for h in hits:
        if h.get("chunk_id") not in seen:
            seen.add(h.get("chunk_id"))
            existing.append(h)
    return existing[:CITATION_MAX]

def _mask_args(args: dict) -> dict:
    out: dict = {}
    for key, value in args.items():
        text = value if isinstance(value, str) else repr(value)
        out[key] = text if len(text) <= ARGS_MASK_CHARS else text[:ARGS_MASK_CHARS] + "…"
    return out


def _usage(ai: AIMessage, state: AgentState) -> dict:
    """token 用量累加；模型不给 usage_metadata 时按 0 记，3d-4 落库前再估算。"""
    usage = ai.usage_metadata or {}
    return {"token_in": state.get("token_in", 0) + (usage.get("input_tokens") or 0),
            "token_out": state.get("token_out", 0) + (usage.get("output_tokens") or 0)}


def route_for(tool_names) -> str:
    """route 由本轮实际调用的工具决定（§3.5.1），优先级 structured > agent > rag；没调工具记 chitchat。"""
    names = set(tool_names)
    if names & STRUCTURED_TOOLS:
        return TurnRoute.structured
    if names - RAG_TOOLS:
        return TurnRoute.agent
    if names & RAG_TOOLS:
        return TurnRoute.rag
    return TurnRoute.chitchat


def _model(role: str):
    model = factory.get_chat_model(role)
    if model is None:
        raise ModelUnavailable(f"llm role {role!r} not configured")
    return model


def session_node(state: AgentState) -> dict:
    """入口：系统提示词版本写进 prompt_ver；首轮 messages 为空时铺 [system, history…, query]，有则不动。"""
    text, version = load_prompt("agent_system")
    if state.get("messages"):
        return {"prompt_ver": version}
    messages = [SystemMessage(content=text)]
    for q, a in state.get("history", ()):
        messages += [HumanMessage(content=q), AIMessage(content=a)]
    messages.append(HumanMessage(content=state["query"]))
    return {"messages": messages, "prompt_ver": version}



def _over_budget(state: AgentState) -> bool:
    """预算边界（红线 26 第四道）：本轮累计 token（进+出）>= agent.max_turn_tokens。
    触顶不再调决策模型、也不调 finalize——再调一次就是绕过预算；答案为空、stop_reason=forced。"""
    return state.get("token_in", 0) + state.get("token_out", 0) >= get_settings().agent.max_turn_tokens


def _budget_exhausted(state: AgentState) -> dict:
    """与墙钟触顶同一出口（§3.5.3）：forced + degraded_flags 追加 turn_budget_flag；route 由已发生的工具决定。"""
    route = route_for(s["name"] for s in state.get("steps", ()))
    return {"stop_reason": StopReason.forced.value, "route": getattr(route, "value", route),
            "degraded_flags": list(state.get("degraded_flags") or []) + [get_settings().agent.turn_budget_flag]}
async def agent_node(state: AgentState, config: RunnableConfig) -> dict:
    """一步决策：决策模型（decision_model）+ 当前角色可见的工具（config.configurable.role）。
    不调工具 = 收尾（final）：用过工具且 answer_model 不同时，由 answer_model 出最终回答。调工具 = 记一步 running。"""
    cfg = get_settings().agent
    role = (config.get("configurable") or {}).get("role", "")
    steps = list(state.get("steps", ()))
    if _over_budget(state):                      # 预算触顶（红线 26）：不调模型，直接收尾
        return _budget_exhausted(state)
    tools = registry.tools_for(role)
    model = _model(cfg.decision_model)
    bound = model.bind_tools(tools) if tools else model
    ai = await bound.ainvoke(state["messages"])
    usage = _usage(ai, state)
    out: dict = {"messages": [ai], **usage}
    calls = list(ai.tool_calls or [])
    if not calls:
        if steps and cfg.answer_model != cfg.decision_model:
            answer_model = _model(cfg.answer_model)
            ai = await answer_model.ainvoke(list(state["messages"]) + [ai, HumanMessage(content=ANSWER_INSTRUCTION)])
            out = {"messages": out["messages"] + [ai], **_usage(ai, {**state, **usage})}
        route = route_for(s["name"] for s in steps)
        logger.info("agent_node final route=%s steps=%d", route, len(steps))
        out.update(stop_reason=StopReason.final.value, route=getattr(route, "value", route))
        return out
    for call in calls:
        steps.append({"started_at": _step_now(), "call_id": call.get("id") or "", "name": call["name"],
                      "args_masked": _mask_args(call.get("args") or {}), "status": ToolCallStatus.running.value})
    out["steps"] = steps
    return out


async def _run_tool(name: str, args: dict, config: RunnableConfig, tenant_id: str | None) -> tuple[str, object]:
    """工具靠 current_tenant 取租户（builtin._tenant）。图节点在 LangGraph 的后台任务里跑，
    请求层 set_tenant 的上下文到不了这里；租户在 state 里，调工具前按 state 设回去，finally 还原。
    asyncio.wait_for 建任务会拷贝当前上下文，工具协程看得到。"""
    try:
        prev = current_tenant()
    except RuntimeError:
        prev = None
    if tenant_id is None:
        return await _run_tool_ctx(name, args, config)
    set_tenant(tenant_id)
    try:
        return await _run_tool_ctx(name, args, config)
    finally:
        set_tenant(prev) if prev else clear_tenant()

async def _run_tool_ctx(name: str, args: dict, config: RunnableConfig) -> tuple[str, str]:
    """跑一次工具，返回 (status, 给模型看的文本)。未注册/超时/异常都当文本交回模型，不抛；ask_user 的信号原样上抛。"""
    timeout = get_settings().agent.tool_timeout_seconds
    try:
        content = await asyncio.wait_for(registry.get(name).ainvoke(args, config), timeout)
    except AskUserRequested:
        raise
    except KeyError:
        return ToolCallStatus.failed, f"未知工具: {name}"
    except asyncio.TimeoutError:
        return ToolCallStatus.failed, f"工具 {name} 超过 {timeout} 秒未返回。请换一种方式，或基于已有信息作答。"
    except Exception as e:  # noqa: BLE001 —— 工具失败当文本交回模型，不让轮次中断
        logger.warning("tool failed name=%s: %s", name, e)
        return ToolCallStatus.failed, f"工具 {name} 执行失败: {type(e).__name__}: {e}"
    return ToolCallStatus.ok, content    # knowledge_search 回 SearchText（带 .hits），tool_node 要读；其余都是 str


def _step_now() -> float:
    """步骤时间戳（epoch 秒）：steps 会进 checkpoint，只放可 JSON 化的标量。"""
    import time

    return time.time()


def _set_step(steps: list[dict], call_id: str, status: str, content: str | None = None) -> None:
    """按 call_id 更新那一步：ok 写 result（截断），failed / skipped 写 error（拒绝原因也在这里），running 两者都清。"""
    index = {s["call_id"]: i for i, s in enumerate(steps)}
    if call_id not in index:
        return
    steps[index[call_id]] = {**steps[index[call_id]], "status": getattr(status, "value", status),   # 存值：枚举成员进 checkpoint 会被 jsonplus 编成 constructor
                             "finished_at": None if status == ToolCallStatus.running else _step_now(),
                             "result": content[:STEP_RESULT_CHARS] if status == ToolCallStatus.ok else None,
                             "error": content if status in (ToolCallStatus.failed, ToolCallStatus.skipped) else None}


async def tool_node(state: AgentState, config: RunnableConfig) -> dict:
    """执行最后一个 AI 消息里的工具调用：只读工具直接跑（单次超时 tool_timeout_seconds）；写工具绝不在这里执行，
    只放 pending_approval、stop_reason=interrupted，交给 approve_node（9-3）。
    ask_user 抛 AskUserRequested → 本轮结束：final + clarify。失败当文本交回模型改参数重试，不让轮次中断。"""
    steps = list(state.get("steps", ()))
    results: list[ToolMessage] = []
    citations = list(state.get("citations") or ())    # 无 reducer 的键：返回全量
    tables = list(state.get("table_results") or ())     # 同上，全量
    for call in state["messages"][-1].tool_calls or []:
        name, args, call_id = call["name"], call.get("args") or {}, call.get("id") or ""
        if name in registry.names() and registry.is_write(name):
            return {"pending_approval": call, "steps": steps, "stop_reason": StopReason.interrupted.value}
        try:
            status, content = await _run_tool(name, args, config, state.get("tenant_id"))
        except AskUserRequested as e:
            _set_step(steps, call_id, ToolCallStatus.ok, e.question)
            return {"messages": [AIMessage(content=e.question)], "steps": steps,
                    "stop_reason": StopReason.final.value, "route": TurnRoute.clarify.value}
        _set_step(steps, call_id, status, content)
        hits = getattr(content, "hits", None)              # 只有 knowledge_search 的 SearchText 带
        table = getattr(content, "table", None)           # 只有 table_query 的 TableText 带
        if table:
            tables = tables + [{"call_id": call_id, **table}]
        if hits:
            citations = _merge_citations(citations, hits)
        results.append(ToolMessage(content=str(content), tool_call_id=call_id, name=name))   # 给模型看的仍是纯文本
    out = {"messages": results, "steps": steps}
    if citations:
        out["citations"] = citations
    if tables:
        out["table_results"] = tables
    return out


async def approve_node(state: AgentState, config: RunnableConfig) -> dict:
    """人在回路（9-3，红线 27）：写工具调用前 interrupt() 挂起等人批准；恢复值为 True / "approve" 才执行。
    hitl.enabled=False 一律按拒绝处理，不放行。拒绝 → step skipped + 拒绝文本交回模型；批准 → 执行（同一套超时）。"""
    cfg = get_settings().agent
    call = state.get("pending_approval")
    if not call:
        raise RuntimeError("approve_node without pending_approval")
    name, args, call_id = call["name"], call.get("args") or {}, call.get("id") or ""
    decision = "reject"
    if cfg.hitl.enabled:
        decision = interrupt({"type": "approval_required", "call_id": call_id, "name": name,
                             "args_masked": _mask_args(args)})
    steps = list(state.get("steps", ()))
    if decision is True or decision == "approve":
        status, content = await _run_tool(name, args, config, state.get("tenant_id"))
    else:
        status = ToolCallStatus.skipped
        content = (f"等待批准超时（{cfg.hitl.timeout_seconds} 秒），未执行 {name}。不要重复同一操作；基于已有信息作答，或说明需要用户授权。"
                 if decision == "timeout" else f"用户拒绝执行 {name}。不要重复同一操作；基于已有信息作答，或说明需要用户授权。")
    _set_step(steps, call_id, status, content)
    return {"messages": [ToolMessage(content=content, tool_call_id=call_id, name=name)],
            "steps": steps, "pending_approval": None, "stop_reason": None}


async def finalize_node(state: AgentState) -> dict:
    """步数触顶（§3.5.3）：去掉工具，用 answer_model（缺则决策模型）强制作答。forced 不是错误、不记 degraded。"""
    cfg = get_settings().agent
    model = factory.get_chat_model(cfg.answer_model) or factory.get_chat_model(cfg.decision_model)
    if model is None:
        raise ModelUnavailable("no llm for finalize")
    ai = await model.ainvoke(list(state["messages"]) + [HumanMessage(content=FINALIZE_INSTRUCTION)])
    route = route_for(s["name"] for s in state.get("steps", ()))
    return {"messages": [ai], **_usage(ai, state), "stop_reason": StopReason.forced.value, "route": getattr(route, "value", route)}
