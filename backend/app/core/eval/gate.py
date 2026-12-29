"""放行闸（10-1 ④）：把一份 EvalReport 变成三态判定。纯函数，阈值可注入。

过（True）  ：n ≥ min_n、检索失败率 ≤ 1 - min_success_rate、有可判定的召回、k == expected_k，且 Recall ≥ min_recall。
不过（False）：样本够、基础设施正常、有召回数字，但召回低于阈值——这是「检索质量问题」。
无法判定（None）：样本不足 / 失败率过高 / 没有可判定的召回 / k ≠ expected_k——基础设施没跑成不是「不过」（红线 18 的闸版本）。
退出码：0 过 / 1 不过 / 2 无法判定。"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.eval.runner import EvalReport


@dataclass(frozen=True, slots=True)
class GateVerdict:
    passed: bool | None  # None = 无法判定，不是「不过」
    reasons: tuple[str, ...]

    @property
    def code(self) -> int:
        return 2 if self.passed is None else (0 if self.passed else 1)


def gate(report: EvalReport, *, min_recall: float = 0.85, min_n: int = 60,
         min_success_rate: float = 0.95, expected_k: int = 5) -> GateVerdict:
    """min_n 可设 0（--allow-small）：开发中小样本只看数字；其余检查照旧，失败率高照样无法判定。"""
    s = report.summary()
    blocking: list[str] = []
    if s["n"] < min_n:
        blocking.append(f"样本不足：n={s['n']} < {min_n}")
    if s["n"] and s["failed"] / s["n"] > 1 - min_success_rate:
        blocking.append(f"检索失败率过高：{s['failed']}/{s['n']} 条没拿到结果——基础设施问题，不是召回差")
    if report.k != expected_k:
        blocking.append(f"阈值按 Recall@{expected_k} 标定，本次 k={report.k}，数字仅供参考")
    if s["recall_chunk"] is None:
        blocking.append("没有可判定的召回：条目都没标 chunk 或都没拿到结果")
    elif s["recall_chunk"] < min_recall:
        blocking.append(f"Recall@{report.k} {s['recall_chunk']:.3f} < {min_recall:.2f}")
    infra = [r for r in blocking if not r.startswith("Recall@")]
    if infra:
        return GateVerdict(None, tuple(blocking))
    return GateVerdict(not blocking, tuple(blocking))
