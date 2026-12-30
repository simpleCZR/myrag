"""PG 全文检索路（FTS road）。只读。
- 数据来源：chunks.tsv（生成列，基于 chunks.header_seg(A) + content_seg(B)）+ documents.kb_id；kb_id 永远参与过滤，RLS 由 session_scope 生效。
- 分词：查询词与索引用同一个 segment()（方案 B）；词间 OR，由 ts_rank_cd 排序。
- 安全：to_tsquery 的词元全部来自分词器并加引号转义，用户输入不会变成查询语法。
- 返回的 metadata 与向量路对齐：content 是干净正文，header_path 是字符串，页码是 page_start / page_end。
- 异常原样抛出，由 HybridRetriever._road 记为 fts_failed。

- 返回的 SearchHit.id = chunks.id，与向量路（chroma id = VectorSyncBackend 的 w.id）同值，RRF 才能跨路去重。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

from sqlalchemy import text

from app.core.config.settings import get_settings
from app.core.db.engine import session_scope
from app.core.db.tenant_ctx import current_tenant
from app.core.rag.segment import segment

from app.core.rag.vectorstore.base import SearchHit

def kb_filter(kb_ids: Sequence[str]) -> list[str]:
    """kb 过滤规范化：去重、保序、非空。禁止无过滤的检索。"""
    out = list(dict.fromkeys(kb_ids))
    if not out:
        raise ValueError("kb_ids 不能为空：禁止无租户过滤的检索")
    return out

def request_scope():
    """请求级 session：必须有租户上下文，SET app.current_tenant（RLS）。

    后台任务没有上下文，构造 PGFtsSearch 时显式传 scope_factory=lambda: session_scope(None)。"""
    return session_scope(current_tenant())

def _or_tsquery(tokens: list[str]) -> str:
    """词元 → '如何' | '配置' | 'GPU'；每个词元加引号并转义，杜绝语法注入。"""
    return " | ".join("'" + t.replace("'", "''") + "'" for t in tokens if t)

class PGFtsSearch:
    """scope_factory: 无参调用，返回 async with 可用的上下文，yield 的 session 支持 await s.execute(sql, params)。
    lang_config / segmenter 不传则取 settings.retrieval；segmenter 传 callable 即覆盖分词器。"""

    def __init__(self, scope_factory: Callable[[], Any] | None = None, *,
                 lang_config: str | None = None,
                 segmenter: Callable[[str], list[str]] | Literal[False] | None = None) -> None:
        self._scope = scope_factory or request_scope
        rs = get_settings().retrieval
        cfg = lang_config or rs.fts_lang_config                   # 必须与 tsv 生成列的配置一致
        # segmenter: callable=用它的分词；False=显式不分词（websearch）；不传=跟随 settings
        self._segment = (segmenter or None) if segmenter is not None else (segment if rs.fts_segmenter == "jieba" else None)
        if self._segment is None:                                    # 不分词：websearch 语法（适合空格分词语言）
            match = f"websearch_to_tsquery('{cfg}', :q)"
        else:
            match = f"to_tsquery('{cfg}', :q)"
        self._sql = text(
            "SELECT c.id AS chunk_id, c.doc_id, d.kb_id, c.content,"
            " c.metadata->>'header_path' AS header_path, c.page_no AS page_start, c.page_end AS page_end,"
            f" ts_rank_cd(c.tsv, {match}) AS score"
            " FROM chunks c JOIN documents d ON d.id = c.doc_id"
            f" WHERE c.tsv @@ {match} AND d.kb_id = ANY(:kb)"
            " ORDER BY score DESC, c.id"
            " LIMIT :k",
        )

    async def search(self, query: str, k: int, kb_ids: Sequence[str]) -> list[SearchHit]:
        kb_ids = kb_filter(kb_ids)
        q = (query or "").strip()
        if not q:
            return []                                                # 空查询不打库
        if self._segment is not None:
            q = _or_tsquery(self._segment(q))
            if not q.strip():
                return []                                            # 分不出有效词元
        params = {"q": q, "kb": list(kb_ids), "k": int(k)}
        async with self._scope() as s:
            rows = (await s.execute(self._sql, params)).mappings().all()
        return [
            SearchHit(
                str(r["chunk_id"]), float(r["score"] or 0.0),
                {"doc_id": str(r["doc_id"]), "kb_id": str(r["kb_id"]), "content": r["content"] or "",
                 "header_path": r["header_path"] or "",                # 与向量路的 metadata 键名一致
                 "page_start": r["page_start"], "page_end": r["page_end"]})
            for r in rows
        ]
