"""混合检索编排：查询向量化 → 向量 + FTS 并行 → RRF → rerank 门控 → top_k。
参数来自 settings.retrieval（configs/*.yaml 三级覆盖），不再在代码里另设默认值。
降级原则（红线 18）：任一路失败/缺能力不致命，记入 degraded 继续服务；两路全失败才抛错——
不把「检索挂了」伪装成「没有结果」。"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.config.settings import RetrievalConfig, get_settings
from app.core.rag.embedders.service import TextEmbeddingService
from app.core.rag.gpu_manager import GPUManager, GPUUse
from app.core.rag.retriever.base import FtsSearcher, HitSource, RerankerLike, SearchHit, VectorSearcher, as_hit
from app.core.rag.retriever.fusion import rrf_fuse
from app.core.rag.retriever.rerank import RerankError, apply_rerank

logger = logging.getLogger(__name__)


class RetrievalUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    hits: list[SearchHit]
    degraded: tuple[str, ...]          # 每条降级一个可读原因，供日志/看板
    rerank_applied: bool
    emb_model: str | None


class HybridRetriever:
    def __init__(self, embedder: TextEmbeddingService, vector: VectorSearcher, fts: FtsSearcher, *,
                 reranker: RerankerLike | None = None, gpu: GPUManager | None = None,
                 config: RetrievalConfig | None = None) -> None:
        self.embedder, self.vector, self.fts = embedder, vector, fts
        self.reranker, self.gpu = reranker, gpu
        self.config = config or get_settings().retrieval   # 测试显式注入，生产走配置链

        self._fts_takes_degraded = "degraded" in inspect.signature(self.fts.search).parameters  # 9.5 B 片：探测可选参数；协议与 _road 不动
    async def retrieve(self, query: str, *, kb_ids: Sequence[str], top_k: int | None = None,
                       rerank: bool | None = None) -> RetrievalResult:
        kb_ids = list(kb_ids)
        if not kb_ids:
            raise ValueError("kb_ids 不能为空：禁止无租户过滤的检索")
        query = (query or "").strip()
        if not query:
            raise ValueError("query 不能为空")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k 必须 >= 1")
        cfg = self.config
        do_rerank = cfg.enable_rerank if rerank is None else rerank
        degraded: list[str] = []

        embedded = await self._query_vector(query, degraded)
        tasks = [asyncio.create_task(self._road(HitSource.FTS, self._search_fts(query, cfg.fts_top_k, kb_ids, degraded), degraded))]
        if embedded is not None:
            vec, emb_model = embedded
            tasks.insert(0, asyncio.create_task(
                self._road(HitSource.VECTOR, self.vector.search(vec, cfg.vector_top_k, kb_ids), degraded)))
        else:
            emb_model = None
        results = await asyncio.gather(*tasks)
        roads = [r for r in results if r is not None]
        if not roads:
            raise RetrievalUnavailable(f"向量与 FTS 检索均失败: {'; '.join(degraded)}")
        if results[-1] == []:  # FTS 任务恒在末位；[] = 正常无命中，不是降级（degraded 只记失败/缺能力）
            logger.info("fts_empty: FTS 路无命中 query=%r kb_ids=%s k=%s", query, kb_ids, cfg.fts_top_k)

        fused = rrf_fuse(roads, k=cfg.rrf_k, fts_index=len(roads) - 1)  # FTS 任务恒在最后（向量插在 0）；单路时无并列，V1 无效
        rerank_applied = False
        if do_rerank and len(fused) > 1:                    # 没有候选就没有 rerank 这一步，不算降级
            if self.reranker is None:
                degraded.append("rerank_unavailable: 未配置 reranker")
            else:
                try:
                    fused = await self._rerank(query, fused[:cfg.rerank_pool])
                    rerank_applied = True
                except RerankError as e:
                    degraded.append(f"rerank_failed: {e}")  # 保持 RRF 序
        for reason in degraded:
            logger.warning("检索降级 query=%r kb_ids=%s: %s", query, kb_ids, reason)
        return RetrievalResult(query, fused[:(top_k or cfg.final_top_k)], tuple(degraded),
                               rerank_applied, emb_model)

    async def _query_vector(self, query: str, degraded: list[str]) -> tuple[list[float], str] | None:
        if not getattr(self.embedder, "available", self.embedder is not None):
            degraded.append("vector_disabled: text_embedding 能力缺失")
            return None
        try:
            vectors = await self.embedder.embed([query])
            if len(vectors) != 1 or not vectors[0]:
                raise ValueError(f"查询向量化返回 {len(vectors)} 条/空向量")
            return [float(x) for x in vectors[0]], self.embedder.model_ver
        except Exception as e:                                # noqa: BLE001
            degraded.append(f"vector_disabled: 查询向量化失败 {type(e).__name__}: {e}")
            return None

    async def _search_fts(self, query, k, kb_ids, degraded):
        """FTS 路调用：带可选 degraded 形参的 search（IdfFtsSearch）才传；老实现按老签名调。"""
        if self._fts_takes_degraded:
            return await self.fts.search(query, k, kb_ids, degraded)
        return await self.fts.search(query, k, kb_ids)

    async def _road(self, source: HitSource, aw, degraded: list[str]) -> list[SearchHit] | None:
        try:
            return [as_hit(h) for h in await aw]              # None = 该路失败；[] = 正常无结果
        except Exception as e:                                # noqa: BLE001
            degraded.append(f"{source.value}_failed: {type(e).__name__}: {e}")
            return None

    async def _rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        assert self.reranker is not None
        if self.gpu is None:
            return await apply_rerank(self.reranker, query, hits)
        async with self.gpu.slot(GPUUse.RESIDENT):            # 本地 rerank 模型占常驻槽位（§3.4.7）
            return await apply_rerank(self.reranker, query, hits)
