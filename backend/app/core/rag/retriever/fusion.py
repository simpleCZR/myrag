"""RRF 融合：score(d) = Σ_路 1 / (k + rank_路(d))，rank 从 1 起；未出现在某路 = 该路贡献 0。"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

from app.core.rag.retriever.base import SearchHit

DEFAULT_RRF_K = 60


def rrf_scores(ranklists: Sequence[Sequence[SearchHit]], *, k: int = DEFAULT_RRF_K) -> dict[str, float]:
    if k < 1:
        raise ValueError("rrf k 必须 >= 1")
    scores: defaultdict[str, float] = defaultdict(float)
    for road in ranklists:
        seen: set[str] = set()
        for rank, hit in enumerate(road, start=1):
            if hit.id in seen:
                continue                      # 同一路内重复命中不重复计分
            seen.add(hit.id)
            scores[hit.id] += 1.0 / (k + rank)
    return dict(scores)


def rrf_fuse(ranklists: Sequence[Sequence[SearchHit]], *, k: int = DEFAULT_RRF_K,
             fts_index: int | None = None,
             top_n: int | None = None) -> list[SearchHit]:
    """返回按 RRF 分降序的命中；score 替换为 RRF 分，元数据取首次出现的那一路。
    并列按 id 升序；给了 fts_index 时并列先信该路名次（V1），None 时与路顺序无关、可复现。"""
    scores = rrf_scores(ranklists, k=k)
    fts_rank = {h.id: r for r, h in enumerate(ranklists[fts_index], 1)} if fts_index is not None and 0 <= fts_index < len(ranklists) else {}
    first: dict[str, SearchHit] = {}
    for road in ranklists:
        for hit in road:
            first.setdefault(hit.id, hit)
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], fts_rank.get(kv[0], 1 << 30), kv[0]))
    hits = [replace(first[cid], score=score) for cid, score in ranked]
    return hits if top_n is None else hits[:top_n]
