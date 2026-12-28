"""condense（1-6）：最近几轮对话 + 当前追问 -> 可独立检索的问题。
无历史直通，不调模型；模型异常/超时/输出不合契约一律回退原问题（红线 15）。
只依赖 LLMClient 协议，不感知具体 provider（红线 23）。"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 8.0          # 改写是前置步骤，不能拖垮整轮
MAX_QUERY_CHARS = 200          # 超过这个长度多半是在回答而不是改写

CONDENSE_SYSTEM = (
    "你负责把对话里的追问改写成不依赖上下文、可以单独用于知识库检索的问题。"
    "把指代（它、这个、该流程）换成所指的对象；保留专有名词、编号和数量。"
    "不要回答问题，不要解释。只输出一个 JSON 对象：{\"query\": \"改写后的问题\"}"
)


async def condense_query(query: str, history: Sequence[tuple[str, str]], llm, *,
                         timeout: float = TIMEOUT_SECONDS) -> tuple[str, str | None]:
    """返回 (检索用问题, 失败原因)。成功时原因为 None。history 是按时间顺序的 (问题, 回答)。"""
    if not history or not query.strip():          # 无历史直通（1-6），不调模型
        return query, None
    messages = [{"role": "system", "content": CONDENSE_SYSTEM},
                {"role": "user", "content": _user_content(query, history)}]
    try:
        text = await asyncio.wait_for(_collect(llm.chat_stream(messages)), timeout)
    except asyncio.TimeoutError:
        reason = f"condense_failed: 超时 {timeout}s"
        logger.warning("condense 回退原问题：%s query=%r", reason, query)
        return query, reason
    except Exception as e:  # noqa: BLE001 —— 任何故障都回退原问题，不让改写断掉主链路
        reason = f"condense_failed: {type(e).__name__}: {e}"
        logger.warning("condense 回退原问题：%s query=%r", reason, query)
        return query, reason
    rewritten = _parse(text)
    if rewritten is None:
        reason = "condense_failed: 输出不合契约"
        logger.warning("condense 回退原问题：%s output=%r", reason, text[:120])
        return query, reason
    return rewritten, None


async def _collect(stream) -> str:
    return "".join([piece async for piece in stream])


def _user_content(query: str, history: Sequence[tuple[str, str]]) -> str:
    lines = ["<对话>"]
    for question, answer in history:
        lines += [f"用户：{question}", f"助手：{answer}"]
    lines += ["</对话>", f"<当前问题>{query}</当前问题>"]
    return "\n".join(lines)


def _parse(text: str) -> str | None:
    """只认 JSON 对象里的非空 query；包在代码围栏或带前后文字也可以，但别的一律不算成功。"""
    body = text.strip()
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(body[start:end + 1])
    except json.JSONDecodeError:
        return None
    query = data.get("query") if isinstance(data, dict) else None
    if not isinstance(query, str):
        return None
    query = query.strip()
    if not query or len(query) > MAX_QUERY_CHARS:
        return None
    return query