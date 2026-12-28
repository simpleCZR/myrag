"""聊天服务（§3.1 语义问答）：
start_turn 建会话、取历史、占一轮号；build_retriever 按配置装检索器；run_turn 出事件流，结束时落库。
有历史时检索前先把追问改写成独立问题（1-6 condense），失败回退原问题（红线 15）。
错误约定：开轮阶段的业务拒绝抛 ChatError（路由转成统一错误包）；流开始以后的故障一律发 SSE 事件，
因为那时响应头已经发出，再抛异常前端只会看到半截流。"""
from __future__ import annotations

import asyncio
import sys
import logging
import time
import uuid

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from sqlalchemy import func, select, update

from app.core.config.constants import ErrorCode, SSEEvent
from app.core.db.models import TurnRoute
from app.core.config.settings import get_settings
from app.core.db import session_scope
from app.core.db.models import ChatSession, Trace, Turn, TurnStatus
from app.core.models import factory
from app.core.rag.embedders.service import TextEmbeddingService

from app.core.rag.gpu_manager import get_gpu_manager
from app.core.rag.prompt_assembler import build_messages, fallback_answer
from app.core.rag.question_transform import condense_query
from app.core.rag.retriever import HybridRetriever, RetrievalUnavailable, SearchHit
from app.core.rag.retriever.fts import PGFtsSearch

logger = logging.getLogger(__name__)

HISTORY_TURNS = 5                          # 进提示词的历史轮数
RETRIEVAL_DOWN_TEXT = "知识库检索暂时不可用，请稍后重试。"


class ChatError(Exception):
    """开轮阶段的业务拒绝：带错误码，路由转成统一错误包。"""

    def __init__(self, code: int, message: str, *, data: dict | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


class _NoVector:
    """向量库装不上时的占位：调用即失败，由 HybridRetriever 记成 vector_failed 并走关键词路。"""

    async def search(self, query_vector, k, kb_ids):
        raise RuntimeError("vector store unavailable")


@dataclass(frozen=True)
class TurnPlan:
    turn_id: uuid.UUID
    session_id: uuid.UUID
    trace_id: str
    history: tuple[tuple[str, str], ...]


async def start_turn(tenant_id: str, *, user_id: uuid.UUID | None, session_id: uuid.UUID | None,
                     query: str) -> TurnPlan:
    """开一轮：没给 session_id 就建会话（标题取问题前 50 字）；取最近几轮历史；写一条 answer 为空的 turn。"""

    async with session_scope(tenant_id) as session:
        if session_id is None:
            chat_session = ChatSession(user_id=user_id, title=query[:50])
            session.add(chat_session)
            await session.flush()
        else:
            chat_session = (await session.execute(
                select(ChatSession).where(ChatSession.id == session_id).with_for_update())).scalars().first()
            if chat_session is None:              # RLS：别的租户的会话查不到，按不存在返回
                raise ChatError(ErrorCode.NOT_FOUND, f"会话不存在: {session_id}")
        # 会话行加着锁，同一会话并发提问时轮次号不会撞 UNIQUE(session_id, seq)
        seq = (await session.execute(
            select(func.coalesce(func.max(Turn.seq), 0))
            .where(Turn.session_id == chat_session.id))).scalar() + 1
        rows = (await session.execute(
            select(Turn.question, Turn.answer).where(Turn.session_id == chat_session.id)
            .order_by(Turn.seq.desc()).limit(HISTORY_TURNS))).all()
        turn = Turn(session_id=chat_session.id, seq=seq, question=query, answer="",
                    route=TurnRoute.rag)
        session.add(turn)
        await session.flush()
        history = tuple((q, a or "") for q, a in reversed(rows))
        return TurnPlan(turn.id, chat_session.id, uuid.uuid4().hex, history)


def build_retriever(tenant_id: str) -> HybridRetriever | None:
    """按当前配置装检索器。装不上返回 None，由 run_turn 按检索不可用处理，不在这里抛。"""
    try:
        embedder = TextEmbeddingService.from_components()
        vector = _NoVector()
        if embedder.available:
            try:
                from app.core.rag.vectorstore.chroma_store import ChromaVectorStore   # 可选依赖
                vector = ChromaVectorStore.from_settings(get_settings().chroma, embedder.model_ver)
            except Exception as e:  # noqa: BLE001 —— 装不上只走关键词路，运行时记降级
                logger.warning("向量库不可用（%s: %s）：检索只走关键词路", type(e).__name__, e)
        # PGFtsSearch 默认读当前租户上下文，而 session_scope 退出时会把它清掉，所以显式给作用域
        return HybridRetriever(embedder, vector, PGFtsSearch(lambda: session_scope(tenant_id)),
                               reranker=factory.get_reranker(), gpu=get_gpu_manager())
    except Exception as e:  # noqa: BLE001 —— 配置问题按检索不可用处理
        logger.error("检索器装配失败（%s: %s）", type(e).__name__, e)
        return None


def _event(name: str, data: dict) -> dict:
    return {"event": name, "data": data}


def _span(name: str, started: float, **data) -> tuple[str, dict]:
    return name, {"ms": int((time.perf_counter() - started) * 1000), **data}


def _fallback_label(reason: str) -> str:
    for key, label in (("vector", "fts_only"), ("fts", "vector_only"), ("rerank", "rrf_order"),
                       ("condense", "original_query")):
        if reason.startswith(key):
            return label
    return "none"


def _citations(hits: list[SearchHit]) -> list[dict]:
    """引用给前端。页码取 page_start：向量路和全文路都给这个键，page_no 只是旧假对象的习惯。
    章节路径有才带 section，老数据和无标题文档没有这个键。"""
    out: list[dict] = []
    for h in hits:
        citation = {"type": "text", "chunk_id": h.id, "doc_id": h.doc_id,
                    "page": h.metadata.get("page_start", h.metadata.get("page_no"))}
        if h.metadata.get("header_path"):
            citation["section"] = h.metadata["header_path"]
        out.append(citation)
    return out


def _estimate(text: str) -> int:
    return max(1, len(text) // 3)             # 拿不到真实用量时的粗估，只用于看板


async def _search_query(query: str, history: Sequence[tuple[str, str]], llm) -> tuple[str, str | None]:
    """检索用的问题（1-6 condense）：开关开且有历史才改写；返回 (检索问题, 改写失败原因或 None)。
    开关关或无模型不记降级——那是配置意图，不是故障。"""
    if not history or llm is None or not get_settings().degrade.enable_query_rewrite:
        return query, None
    return await condense_query(query, history, llm)


async def _persist(tenant_id: str, plan: TurnPlan, *, answer: str, route: str, degraded: list[str],
                   citations: list[dict], spans: list[tuple[str, dict]],
    status: TurnStatus, stop_reason: str) -> None:
    async with session_scope(tenant_id) as session:
        await session.execute(
            update(Turn).where(Turn.id == plan.turn_id)
            .values(answer=answer, route=route, degraded={"items": degraded}, citations=citations, status=status, stop_reason=stop_reason,
                finished_at=func.now())
            .execution_options(synchronize_session=False))
        for name, data in spans:
            session.add(Trace(turn_id=plan.turn_id, trace_id=plan.trace_id,
                              span_name=name, span_data=data))


async def run_turn(plan: TurnPlan, *, tenant_id: str, query: str, kb_id: uuid.UUID | None,
                   retriever: HybridRetriever | None, llm) -> AsyncIterator[dict]:
    """一轮问答的事件流：citation → degraded → token… → turn_end。
    检索两路全失败发 error(50001) 并结束；生成失败或未配模型退回原文片段并发 degraded。
    流结束（包括客户端断开）时把答案、引用、降级项和 span 写库。"""
    answer: list[str] = []
    citations: list[dict] = []
    degraded: list[str] = []
    spans: list[tuple[str, dict]] = []
    usage = None
    status: TurnStatus | None = None
    stop_reason: str | None = None
    route = TurnRoute.rag if kb_id is not None else TurnRoute.chitchat
    try:
        hits: list[SearchHit] = []
        if kb_id is not None:
            started = time.perf_counter()
            try:
                if retriever is None:
                    raise RetrievalUnavailable("检索器未配置")
                search_query, rewrite_reason = await _search_query(query, plan.history, llm)
                result = await retriever.retrieve(search_query, kb_ids=[str(kb_id)])
                hits, degraded = list(result.hits), list(result.degraded)
                if rewrite_reason:  # 改写失败回退原问题，记降级（红线 15）
                    degraded.append(rewrite_reason)
            except RetrievalUnavailable as e:
                degraded.append(f"retrieval_failed: {e}")
                spans.append(_span("retrieve", started, error=str(e)))
                answer.append(RETRIEVAL_DOWN_TEXT)
                yield _event(SSEEvent.DEGRADED, {"reason": "检索不可用", "fallback": "none"})
                yield _event(SSEEvent.TOKEN, {"text": RETRIEVAL_DOWN_TEXT})
                yield _event(SSEEvent.ERROR, {"code": ErrorCode.RETRIEVAL_FAILED,
                                             "message": "知识库检索暂时不可用"})
                yield _event(SSEEvent.TURN_END, {"turn_id": str(plan.turn_id),
                                                  "session_id": str(plan.session_id),
                                                  "token_in": 0, "token_out": 0})
                status, stop_reason = TurnStatus.completed, "final"
                return
            spans.append(_span("retrieve", started, hits=len(hits), rewritten=search_query != query,
                               degraded=list(degraded)))
            citations = _citations(hits)
            for citation in citations:
                yield _event(SSEEvent.CITATION, citation)
            for reason in degraded:
                yield _event(SSEEvent.DEGRADED, {"reason": reason, "fallback": _fallback_label(reason)})

        messages = build_messages(query, hits, plan.history)
        token_in = sum(len(m["content"]) for m in messages) // 3
        started = time.perf_counter()
        if llm is not None:
            try:
                async for piece in llm.chat_stream(messages, with_usage=True):
                    answer.append(piece)
                    yield _event(SSEEvent.TOKEN, {"text": piece})
                usage = getattr(llm, "last_usage", None)
            except Exception as e:  # noqa: BLE001 —— 生成失败退回原文片段（5-8），不让主链路断
                degraded.append(f"generation_failed: {type(e).__name__}: {e}")
                logger.warning("生成失败，退回原文片段 turn=%s: %s", plan.turn_id, e)
                answer = [fallback_answer(hits)]
                yield _event(SSEEvent.DEGRADED, {"reason": "生成失败", "fallback": "raw_chunks"})
                yield _event(SSEEvent.TOKEN, {"text": answer[0]})
        else:
            degraded.append("llm_unavailable: 未配置 LLM")
            answer = [fallback_answer(hits)]
            yield _event(SSEEvent.DEGRADED, {"reason": "模型未配置", "fallback": "raw_chunks"})
            yield _event(SSEEvent.TOKEN, {"text": answer[0]})
        token_in = (usage or {}).get("prompt_tokens") or token_in
        token_out = (usage or {}).get("completion_tokens") or _estimate("".join(answer))
        spans.append(_span("generate", started, tokens_in=token_in, tokens_out=token_out))
        status, stop_reason = TurnStatus.completed, "final"
        yield _event(SSEEvent.TURN_END, {"turn_id": str(plan.turn_id), "session_id": str(plan.session_id),
                                        "token_in": token_in, "token_out": token_out})
    finally:
        if status is None:  # abnormal exit: client gone / cancelled -> cancelled, else failed
            exc = sys.exc_info()[0]
            status, stop_reason = (
                (TurnStatus.cancelled, "cancelled")
                    if exc in (GeneratorExit, asyncio.CancelledError, KeyboardInterrupt)
                    else (TurnStatus.failed, "failed")
            )
        # shield：客户端中途断开时也要把已生成的部分存下来
        await asyncio.shield(_persist(tenant_id, plan, answer="".join(answer), status=status, stop_reason=stop_reason, route=route,
                                      degraded=degraded, citations=citations, spans=spans))