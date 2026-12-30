"""检索/路由指标（10-1）。纯函数：不碰检索器、不读文件——取数是 runner 的事。

口径：
- recall@k = 前 k 个去重命中里相关项数 / 相关项总数；k 之外不算，重复命中只算一次且不占名次。
- MRR@k = 第一个相关命中名次的倒数；前 k 里没有相关项记 0。
- route_accuracy 只统计 expected 与 predicted 均非 None 的条目（评测集可以暂时没有路由标签；未提供 route_fn 时 predicted 全为 None）；分母为 0 返回 None。
"""

from __future__ import annotations

from collections.abc import Collection, Sequence


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k 必须是 >= 1 的整数: {k!r}")


def _top_k(ids: Sequence[str], k: int) -> list[str]:
    return list(dict.fromkeys(ids))[:k]  # 去重保序，再截 k


def recall_at_k(ids: Sequence[str], relevant: Collection[str], k: int) -> float:
    _check_k(k)
    rel = set(relevant)
    if not rel:
        raise ValueError("relevant 不能为空：没有正确答案的条目不该进评测集")
    return len(rel.intersection(_top_k(ids, k))) / len(rel)


def mrr_at_k(ids: Sequence[str], relevant: Collection[str], k: int) -> float:
    _check_k(k)
    rel = set(relevant)
    if not rel:
        raise ValueError("relevant 不能为空：没有正确答案的条目不该进评测集")
    for rank, hit in enumerate(_top_k(ids, k), 1):
        if hit in rel:
            return 1.0 / rank
    return 0.0


def route_accuracy(expected: Sequence[str | None], predicted: Sequence[str | None]) -> float | None:
    if len(expected) != len(predicted):
        raise ValueError("expected 与 predicted 长度不一致")
    pairs = [(e, p) for e, p in zip(expected, predicted, strict=True) if e is not None and p is not None]  # 没做路由判定（predicted None）的条目不进分母
    return sum(e == p for e, p in pairs) / len(pairs) if pairs else None


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
