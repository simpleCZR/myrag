"""流翻译器（§3.5.1，3d-4a）：LangGraph 的节点更新 → SSE 结构事件。纯函数，不认识模型和工具。
token 流由 LangGraph 的 messages 模式直接产出，不经过这里。这里只发：
tool_call（决策：要调什么）/ step（进度：第几步，上限几步）/ tool_result（结束：状态 + 截断预览）
/ degraded（触顶强制收尾）/ interrupt（写工具等人批准）。steps 每次都是全量，所以按 call_id 去重。"""
from __future__ import annotations

from typing import Any

from app.core.config.constants import SSEEvent

PREVIEW_CHARS = 200       # tool_result.preview：结果/错误截断
FINISHED = frozenset({"ok", "failed", "skipped"})


def event(name: str, data: dict[str, Any]) -> dict:
    """统一事件包：{"event": 名, "data": {...}}，和 chat.py 的 _event 同形。"""
    return {"event": name, "data": data}


class Translator:
    """一次 run_turn 一个实例；有状态只为了去重。"""

    def __init__(self, max_steps: int = 0) -> None:
        self.max_steps = max_steps
        self._announced: set[str] = set()      # 发过 tool_call 的 call_id
        self._reported: set[str] = set()      # 发过 tool_result 的 call_id

    def on_update(self, node: str, update: dict) -> list[dict]:
        """节点更新 → 事件列表。agent：要调的工具 + 进度；tools/approve：结束的步骤；finalize：降级。"""
        out: list[dict] = []
        steps = list(update.get("steps") or ())
        if node == "agent":
            messages = update.get("messages") or []
            ai = messages[-1] if messages else None
            masked = {s.get("call_id"): s.get("args_masked") or {} for s in steps}   # 参数只从 steps 取：节点已脱敏，原始 args 不出网
            for call in (getattr(ai, "tool_calls", None) or []):
                call_id = call.get("id") or ""
                if call_id in self._announced:
                    continue
                self._announced.add(call_id)
                out.append(event(SSEEvent.TOOL_CALL, {
                    "call_id": call_id, "name": call["name"], "args_masked": masked.get(call_id, {})}))
            if ai is not None and getattr(ai, "tool_calls", None):
                out.append(event(SSEEvent.STEP, {"index": len(steps), "max_steps": self.max_steps}))
        if node in ("tools", "approve", "finalize"):
            for s in steps:
                call_id = s.get("call_id") or ""
                if s.get("status") in FINISHED and call_id not in self._reported:
                    self._reported.add(call_id)
                    text = s.get("result") or s.get("error") or ""
                    out.append(event(SSEEvent.TOOL_RESULT, {
                        "call_id": call_id, "name": s.get("name", ""), "status": s["status"],
                        "preview": text[:PREVIEW_CHARS]}))
        if node == "finalize":
            out.append(event(SSEEvent.DEGRADED, {"reason": "max_steps", "fallback": "forced_answer"}))
        return out

    def on_interrupt(self, payload: dict) -> dict:
        """approve_node 挂起时的 __interrupt__ 载荷 → interrupt 事件（参数已由节点脱敏）。"""
        return event(SSEEvent.INTERRUPT, {"call_id": payload.get("call_id", ""), "name": payload.get("name", ""),
                                          "args_masked": payload.get("args_masked", {}),
                                          "reason": payload.get("type", "")})
