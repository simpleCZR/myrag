"""9.5 B 片：FTS 池内按 idf 重排（附录 B 的 score，落到请求路径）。

池仍由 PGFtsSearch 取（k·5，ts_rank_cd 序），这里只换顺序：
  score(h) = Σ_t idf(t) · c(t, h) / (c(t, h) + 1)，t 取自查询词元
  idf(t)   = ln(1 + (N − df + 0.5) / (df + 0.5))    Lucene 平滑；df = 0 也打分，不算降级
统计来自 fts_df_stats（A 片）。拿不到统计（DfStatsUnavailable / 其他异常 / N = 0）→ 回退池序并记
degraded（fts_idf_unavailable / fts_idf_failed），检索本身不失败（§6）。
df 的键是 to_tsvector('simple', …) 的词元（小写），而 segment() 不转小写：查询词与正文计数两侧都 .lower()。
score 数 h.metadata['content'] 与 h.metadata['header_path'] 两处词元（§9.6，2026-12-30：df 的键来自 tsv = header_seg + content_seg，标题词计入 df；打分侧同样数 header_path，两处同一 segment()，键对齐；计数不乘权重）。并列保持池序（稳定排序）。
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from app.core.config.settings import RetrievalConfig, get_settings
from app.core.rag.df_stats import DfStats, DfStatsUnavailable, get_stats
from app.core.rag.retriever.fts import PGFtsSearch, request_scope
from app.core.rag.segment import segment

logger = logging.getLogger(__name__)

POOL_FACTOR = 5  # 池 = k·5（附录 B）
DEGRADED_UNAVAILABLE = "fts_idf_unavailable"
DEGRADED_FAILED = "fts_idf_failed"

StatsLoader = Callable[[str], Awaitable[DfStats]]


def _fallback(pool: Sequence[Any], k: int, degraded: list[str] | None, reason: str, e: Any) -> list[Any]:
    """回退池序（= ts_rank_cd 的 top-k）并记降级原因；degraded 为 None 时只回退。"""
    if degraded is not None:
        detail = e if isinstance(e, str) else f"{type(e).__name__}: {e}"
        degraded.append(f"{reason}: {detail[:200]}")
    return list(pool[:k])


class IdfFtsSearch(PGFtsSearch):
    """PG FTS 读路径 + 池内 idf 重排。FtsSearcher 协议不变：search 只多一个可选的 degraded。"""

    def __init__(
        self,
        scope_factory,
        *,
        lang_config: str = "simple",
        segmenter=None,
        tenant_id: str,
        stats: StatsLoader | None = None,
    ) -> None:
        super().__init__(scope_factory, lang_config=lang_config, segmenter=segmenter)
        # tenant_id 显式给：session_scope 退出时会清掉租户上下文（assembly.build_retriever 的注释）
        self._tenant_id = tenant_id
        self._stats: StatsLoader = stats or get_stats

    async def search(self, query, k, kb_ids, degraded: list[str] | None = None) -> list[Any]:
        pool = await super().search(query, k * POOL_FACTOR, kb_ids)
        if not pool:
            return []  # 池空：原样返回，由 retrieve() 记 fts_empty
        try:
            st = await self._stats(self._tenant_id)
        except DfStatsUnavailable as e:
            return _fallback(pool, k, degraded, DEGRADED_UNAVAILABLE, e)
        except Exception as e:  # noqa: BLE001 —— 统计路径任何失败都退回池序，检索不因此失败（§6）
            return _fallback(pool, k, degraded, DEGRADED_FAILED, e)
        if st.ndoc <= 0:
            return _fallback(pool, k, degraded, DEGRADED_UNAVAILABLE, "ndoc=0")
        toks = {t.lower() for t in segment(query) if t}
        if not toks:
            return list(pool[:k])  # 没有可打分的词元（池已非空）：保持池序，不算降级
        ndf = st.ndf
        idf = {t: math.log(1 + (st.ndoc - ndf.get(t, 0) + 0.5) / (ndf.get(t, 0) + 0.5)) for t in toks}
        counts: dict[str, Counter] = {}

        def score(h) -> float:
            key = str(h.id)
            c = counts.get(key)
            if c is None:
                meta = getattr(h, "metadata", None) or {}
                c = Counter(t.lower() for t in segment(meta.get("content") or "") if t)
                c.update(t.lower() for t in segment(meta.get("header_path") or "") if t)  # §9.6：df 含标题词，打分侧同样数标题（同一 segment()，不乘权重）
                counts[key] = c
            return sum(idf[t] * c[t] / (c[t] + 1) for t in toks if c[t])

        # 稳定排序：并列保持池序（池 SQL 已按 score DESC, id 定序），全零分时不会退化成按 id 乱序
        return sorted(pool, key=lambda h: -score(h))[:k]


def build_fts(tenant_id: str, scope_factory=None, *, cfg: RetrievalConfig | None = None):
    """按配置装 FTS 读路径（9.5 L91 的开关）。关着时与原来的 PGFtsSearch(...) 完全一致。
    只在 fts_idf 为真且 fts_segmenter == "jieba" 时换 IdfFtsSearch：df 的键来自索引侧 segment()，
    fts_segmenter != jieba 时池词来自 websearch_to_tsquery，两边口径对不上，不开。"""
    c = cfg or get_settings().retrieval
    sf = scope_factory or (lambda: request_scope())
    if c.fts_idf and c.fts_segmenter == "jieba":
        return IdfFtsSearch(sf, lang_config=c.fts_lang_config, tenant_id=tenant_id)
    return PGFtsSearch(sf)
