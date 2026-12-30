"""golden_set 的执行层（10-1）：给一个装好的 HybridRetriever 和一组 GoldenItem，逐条检索、算指标、出报告。

只依赖 retriever 的公开接口（retrieve → RetrievalResult）和 golden/metrics；不碰 PG、不碰 factory——
装配是调用方的事（生产用 app.core.rag.assembly.build_retriever(tenant_id)），评测集的 kb_ids 必须属于同一个租户。
一条检索失败（RetrievalUnavailable 或任何异常）→ 该条指标全 None、error 记原因——系统故障不混进「召回差」（红线 18）。
逐条串行：评测要的是可复现的数字，并发只会把 GPU 信号量的等待噪声混进来。
recall@k 的有效上限是 min(vector_top_k, fts_top_k)：retrieve 的 top_k 只截融合结果，各路取多少由 config 决定。"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from app.core.eval.golden import GoldenItem
from app.core.eval.metrics import mean, mrr_at_k, recall_at_k, route_accuracy

if TYPE_CHECKING:
    from app.core.rag.retriever import HybridRetriever

RouteFn = Callable[[str], str | None]


def _hit_row(rank: int, hit: Any) -> dict[str, Any]:
    """报告里的命中摘要：rank / chunk id / doc id / 分数 / reranker 看到的文本头 80 字。"""
    meta = getattr(hit, "metadata", None)
    meta = meta if isinstance(meta, Mapping) else {}
    head = f"{meta.get('header_path') or ''} {getattr(hit, 'content', '') or ''}"
    return {"rank": rank, "id": str(hit.id), "doc_id": _doc_id(hit),
            "score": round(float(hit.score or 0.0), 4), "head": " ".join(head.split())[:80]}

def _doc_id(hit: Any) -> str | None:
    meta = getattr(hit, "metadata", None)
    return meta.get("doc_id") if isinstance(meta, Mapping) else None


@dataclass(frozen=True, slots=True)
class ItemResult:
    id: str
    query: str  # 报告自包含：读报告不必回查评测集
    tags: tuple[str, ...]
    recall_chunk: float | None  # 严格口径：chunk id；条目没标 chunk 就是 None
    recall_doc: float | None  # 宽松口径：同文档即算对；条目没标 doc 就是 None
    mrr_chunk: float | None
    rerank_applied: bool | None
    degraded: tuple[str, ...]
    error: str | None  # None = 这条拿到了检索结果；否则 "<异常类型>: <消息>"
    expected_route: str | None = None
    predicted_route: str | None = None
    hits: tuple[dict[str, Any], ...] = ()  # 被评判的前 k 个命中：排第 2 时第 1 名是谁

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True, slots=True)
class EvalReport:
    k: int
    items: tuple[ItemResult, ...]
    meta: Mapping[str, Any]  # 本次评测的配置快照（k/top_k/per_road_k/条数 + 调用方给的 capability_report 等）

    def summary(self, tag: str | None = None) -> dict[str, float | None]:
        """整体（tag=None）或按标签分层。recall_*/mrr 只对拿到结果的条目平均；route_accuracy 只对有标签且做了路由判定（predicted 非 None）的条目。"""
        sel = [r for r in self.items if tag is None or tag in r.tags]
        ok = [r for r in sel if r.ok]
        return {
            "n": len(sel),
            "failed": len(sel) - len(ok),
            "recall_chunk": mean([r.recall_chunk for r in ok]),
            "recall_doc": mean([r.recall_doc for r in ok]),
            "mrr_chunk": mean([r.mrr_chunk for r in ok]),
            "degraded_rate": mean([float(bool(r.degraded)) for r in ok]),
            "rerank_rate": mean([None if r.rerank_applied is None else float(r.rerank_applied) for r in ok]),
            "route_accuracy": route_accuracy([r.expected_route for r in sel], [r.predicted_route for r in sel]),
        }

    def tags(self) -> list[str]:
        return sorted({t for r in self.items for t in r.tags})

    def to_json(self, indent: int | None = 2) -> str:
        body = {
            "meta": dict(self.meta),
            "summary": self.summary(),
            "by_tag": {t: self.summary(t) for t in self.tags()},
            "items": [asdict(r) for r in self.items],
        }
        return json.dumps(body, ensure_ascii=False, indent=indent)


async def run_golden(
    retriever: HybridRetriever, items: Sequence[GoldenItem], *, k: int,
    route_fn: RouteFn | None = None, meta: Mapping[str, Any] | None = None,
) -> EvalReport:
    """逐条 retrieve 并算指标。评测集为空、k < 1 都是调用方 bug，直接抛。"""
    if k < 1:
        raise ValueError(f"k 必须 >= 1: {k!r}")
    if not items:
        raise ValueError("评测集为空")
    cfg = getattr(retriever, "config", None)
    final_top_k = getattr(cfg, "final_top_k", None)
    top_k = max(k, final_top_k or 0)  # retrieve 只按 top_k 截融合结果；取 max 保证前 k 个完整
    results: list[ItemResult] = []
    for item in items:
        predicted = route_fn(item.query) if route_fn else None  # 路由判定独立于检索成败
        try:
            res = await retriever.retrieve(item.query, kb_ids=item.kb_ids, top_k=top_k)
        except Exception as e:  # noqa: BLE001 —— 评测层把一切异常记成该条失败，不让一条坏数据中断整次评测
            results.append(ItemResult(item.id, item.query, item.tags, None, None, None, None, (),
                                     f"{type(e).__name__}: {e}", item.route, predicted))
            continue
        ids = [h.id for h in res.hits]
        docs = [d for d in (_doc_id(h) for h in res.hits) if d]
        results.append(ItemResult(
            item.id, item.query, item.tags,
            recall_at_k(ids, item.relevant_chunk_ids, k) if item.relevant_chunk_ids else None,
            recall_at_k(docs, item.relevant_doc_ids, k) if item.relevant_doc_ids else None,
            mrr_at_k(ids, item.relevant_chunk_ids, k) if item.relevant_chunk_ids else None,
            res.rerank_applied, tuple(res.degraded), None, item.route, predicted,
            tuple(_hit_row(n, h) for n, h in enumerate(res.hits[:k], 1)),
        ))
    m = dict(meta or {})
    m.setdefault("k", k)
    m["top_k"] = top_k
    m["per_road_k"] = [getattr(cfg, "vector_top_k", None), getattr(cfg, "fts_top_k", None)]  # k 超过它，召回上限被路截断
    m["n_items"] = len(items)
    return EvalReport(k, tuple(results), m)
