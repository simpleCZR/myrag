"""rerank 门控的核心：只重排不丢结果；任何异常 → RerankError，由调用方降级。
送去重排的文本带标题路径：reranker 和向量索引看到的是同一段话。"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from app.core.rag.retriever.base import RerankerLike, SearchHit, hit_text

class RerankError(RuntimeError):
    pass

async def apply_rerank(reranker: RerankerLike, query: str, hits: Sequence[SearchHit],
                      *, top_n: int | None = None) -> list[SearchHit]:
    if not hits:
        return []
    if top_n is not None and top_n < 1:
        raise ValueError("top_n 必须 >= 1")
    try:
        ranked = await reranker.rerank(query, [hit_text(h) for h in hits])
    except Exception as e:                               # noqa: BLE001
        raise RerankError(f"rerank 调用失败: {type(e).__name__}: {e}") from e

    out: list[SearchHit] = []
    taken: set[int] = set()
    for item in ranked:
        try:
            idx, score = int(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError) as e:
            raise RerankError(f"rerank 返回格式非法: {item!r}") from e
        if not 0 <= idx < len(hits):
            raise RerankError(f"rerank 索引越界: {idx}（候选 {len(hits)}）")
        if math.isnan(score):
            raise RerankError(f"rerank 返回 NaN 分数: {item!r}")
        if idx in taken:
            continue                                    # 重复索引：以首次为准
        taken.add(idx)
        out.append(replace(hits[idx], score=score))
    out.extend(h for i, h in enumerate(hits) if i not in taken)   # 未返回的按原序补齐
    return out if top_n is None else out[:top_n]
