"""内置工具（§3.5.2）：knowledge_search / list_knowledge_bases 只读，ask_user 无副作用。
租户来自 current_tenant 上下文（和 FTS 同一个 ContextVar）；请求层设的上下文到不了图里，由 tool_node 按 state["tenant_id"] 设回，工具自己不接 tenant 参数；知识库归属在 RLS 会话里查，
查不到一律按「不存在」告诉模型，不泄露它是否属于别的租户（与 api.deps.kb_owned 同一原则；分层上 core 不 import api）。
失败当文本返回给模型，让它改参数重试；ask_user 是唯一例外：抛 AskUserRequested，由 agent 工具节点转成中断（9-3）。
正文截到 SNIPPET_CHARS：命中是给模型读的，不是给前端的。"""
from __future__ import annotations

import logging
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.core.db import current_tenant, session_scope
from app.core.db.models import KnowledgeBase
from app.core.config.settings import get_settings
from app.core.mcp import tool_registry
from app.core.rag.retriever import RetrievalUnavailable
from app.core.rag.retriever.base import SearchHit, hit_text

logger = logging.getLogger(__name__)
SNIPPET_CHARS = 400                      # 每条命中给模型看的正文上限


class AskUserRequested(Exception):
    """ask_user 的信号：携带要问用户的问题，由 agent 工具节点转成 interrupt。"""

    def __init__(self, question: str) -> None:
        super().__init__(question)
        self.question = question


class KnowledgeSearchArgs(BaseModel):
    query: str = Field(description="检索问题；用自然语言，不要带命令")
    kb_id: str = Field(description="知识库 id（uuid），来自 list_knowledge_bases 或用户指定")
    top_k: int = Field(5, ge=1, le=20, description="返回条数")


class ListKnowledgeBasesArgs(BaseModel):
    pass                                  # 无参数；空模型也要给，schema 才完整
class TableQueryArgs(BaseModel):
    query: str = Field(description="要回答的自然语言问题；需要精确数值 / 汇总 / 时间范围时用")
    table_name: str | None = Field(None, description="已确定要查的表名；可省略，系统按问题自动选表")


class AskUserArgs(BaseModel):
    question: str = Field(description="要问用户的问题，一句话，带上下文")


NO_TENANT_MSG = "缺少租户上下文：工具只能在已登录的请求里调用"


class SearchText(str):
    """knowledge_search 的结果：给模型看的文本 + 命中列表。tool_node 读 .hits 写进 state.citations（§2.4 citation）。"""

    def __new__(cls, text: str, hits: list[dict]):
        self = super().__new__(cls, text)
        self.hits = hits
        return self

def _tenant() -> str | None:
    """当前租户；上下文未设置返回 None，由调用方按「未登录」处理。"""
    try:
        return current_tenant()
    except RuntimeError:
        return None


async def kb_visible(kb_id: str, tenant_id: str) -> bool:
    """归属校验：RLS 会话里查得到 = 本租户的。别的租户的和不存在的同样返回 False。"""
    try:
        key = uuid.UUID(kb_id)
    except ValueError:
        return False
    async with session_scope(tenant_id) as session:
        row = (await session.execute(select(KnowledgeBase.id).where(KnowledgeBase.id == key))).first()
    return row is not None


async def knowledge_search(query: str, kb_id: str, top_k: int = 5) -> str:
    tenant_id = _tenant()
    if tenant_id is None:
        return NO_TENANT_MSG
    if not await kb_visible(kb_id, tenant_id):
        return f"知识库不存在或无权访问: {kb_id}。先用 list_knowledge_bases 查可用知识库。"
    from app.core.rag.assembly import build_retriever    # 延迟 import：装配要装模型，也避免循环
    retriever = build_retriever(tenant_id)
    if retriever is None:
        return "知识库检索暂时不可用。"
    try:
        result = await retriever.retrieve(query, kb_ids=[kb_id], top_k=top_k)
    except RetrievalUnavailable as e:
        logger.warning("知识库检索两路皆败 query=%r kb_id=%s: %s", query, kb_id, e)  # 9.8：原因只在异常文本里，这里不留痕就没了
        return "知识库检索暂时不可用（向量与关键词两路都失败）。"
    except ValueError as e:
        return f"参数无效: {e}"
    if not result.hits:
        return "没有检索到相关内容。可以换个说法，或确认知识库里有没有这部分内容。"
    lines = []
    for i, h in enumerate(result.hits, 1):
        page = h.metadata.get("page_start", h.metadata.get("page_no"))
        head = f"[{i}] doc_id={h.doc_id} chunk_id={h.id}"
        if page is not None:
            head += f" page={page}"
        if h.metadata.get("header_path"):
            head += f" section={h.metadata['header_path']}"
        lines.append(head + "\n" + hit_text(h)[:SNIPPET_CHARS])
    if result.degraded:
        lines.append("degraded: " + ", ".join(result.degraded))   # 让模型知道结果可能偏弱
    def _cite(h) -> dict:                       # 和 RAG 时代的 citation 事件同形
        page = h.metadata.get("page_start", h.metadata.get("page_no"))
        out = {"type": "text", "chunk_id": h.id, "doc_id": h.doc_id, "score": round(float(h.score), 4)}
        if page is not None:
            out["page"] = page
        if h.metadata.get("header_path"):
            out["section"] = h.metadata["header_path"]
        return out
    return SearchText("\n\n".join(lines), [_cite(h) for h in result.hits])


async def list_knowledge_bases() -> str:
    tenant_id = _tenant()
    if tenant_id is None:
        return NO_TENANT_MSG
    async with session_scope(tenant_id) as session:
        rows = (await session.execute(
            select(KnowledgeBase.id, KnowledgeBase.name).order_by(KnowledgeBase.name))).all()
    if not rows:
        return "当前租户还没有知识库。"
    return "\n".join(f"{k} {name}" for k, name in rows)


async def table_query(query: str, table_name: str | None = None) -> str:
    """精确数据查询（1-8）：租户来自上下文；链路在 rag.tables.query，开关关着时那边直接回「未启用」。"""
    tenant_id = _tenant()
    if tenant_id is None:
        return NO_TENANT_MSG
    from app.core.rag.tables.query import run_table_query    # 延迟 import：query 模块带 sqlglot，不在启动时加载
    return await run_table_query(query, table_name, tenant_id)

async def ask_user(question: str) -> str:
    raise AskUserRequested(question)    # 正常不会返回：节点把异常转成中断


def register_builtin_tools() -> list[str]:
    """应用启动时调一次（幂等）：已登记的跳过。"""
    specs = (
        ("knowledge_search", "在指定知识库里做混合检索，返回带出处的片段。kb_id 必须取自 list_knowledge_bases 的返回，不要自行构造", KnowledgeSearchArgs, knowledge_search),
        ("list_knowledge_bases", "列出当前租户可用的知识库 id 和名称", ListKnowledgeBasesArgs, list_knowledge_bases),
        ("ask_user", "信息不够、必须由用户决定时，向用户提一个问题并等待回答", AskUserArgs, ask_user),
    )
    if get_settings().text2sql.enabled:      # 关着就不给模型看这个工具，省一次调用
        specs += (("table_query", "按自然语言查询已登记的业务表，返回精确数据（只读 SELECT，结果列带注释）。只查已登记的业务表，表名不要凭空构造",
                   TableQueryArgs, table_query),)
    for name, description, schema, fn in specs:
        if name in tool_registry.names():
            continue
        tool_registry.register_structured(name, description, schema, coroutine=fn, side_effect=False)
    return tool_registry.names()
