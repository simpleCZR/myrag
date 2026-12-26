"""三写一致性（§3.4.4，红线 11）。

设计要点：
- 幂等锚点是 chunk id 本身（TextChunker.build_ids 产出的确定性 id）：FTS 行与向量均以同一 id upsert，
  重跑、重试、部分失败后的补偿都是「同 id 再写一次」，不会产生重复行/向量。
- 状态只按 chunk × 步骤 记录，不从父文档状态推断；doc 级状态只是汇总。
- FTS 与向量两步相互独立，并行执行；每步内部按 max_attempts 重试，只重发未成功的 chunk。
- 任何一步整体失败而另一步成功 => partial，失败集合可查询，供对账任务补偿。
- 全量写入前先校验（缺向量 / 无内容），宁可一次不写，也不制造必然的 partial。
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from app.core.config.constants import DocStatus


class SyncStep(StrEnum):
    FTS = "fts"
    VECTOR = "vector"


ALL_STEPS: tuple[SyncStep, ...] = (SyncStep.FTS, SyncStep.VECTOR)


class StepOutcome(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"
    SKIPPED = "skipped"


SETTLED = (StepOutcome.INDEXED, StepOutcome.SKIPPED)      # 终态：不再重试
RETRYABLE = (StepOutcome.PENDING, StepOutcome.FAILED)      # 可重试


@dataclass(frozen=True)
class ChunkWrite:
    """一次写入的最小单元：id 即幂等锚点。"""
    id: str
    doc_id: str
    content: str = ""
    embedding: Sequence[float] | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


class PartialWriteError(Exception):
    """后端批量写入中只有部分 chunk 失败时抛出，携带失败 id 列表以便精确记录。"""

    def __init__(self, failed_ids: Sequence[str], message: str = "") -> None:
        super().__init__(message or f"部分 chunk 写入失败: {len(failed_ids)} 个")
        self.failed_ids = sorted(set(failed_ids))


class SyncBackend(Protocol):
    """一个写入步骤的后端（FTS 的 PG 实现、向量的 VectorStore 适配器各实现一个）。"""

    async def apply(self, upserts: Sequence[ChunkWrite], deletes: Sequence[str]) -> int: ...


class SyncReport:
    """chunk × 步骤 的结果矩阵 + 汇总。"""

    def __init__(self, doc_id: str, upsert_ids: Sequence[str], delete_ids: Sequence[str] = (),
                 steps: Sequence[SyncStep] = ALL_STEPS) -> None:
        self.doc_id = doc_id
        self.upsert_ids = list(upsert_ids)
        self.delete_ids = list(delete_ids)
        self.outcomes: dict[str, dict[SyncStep, StepOutcome]] = {
            i: {s: StepOutcome.PENDING for s in steps} for i in self.upsert_ids
        }
        # 无删除时该步骤天然无事可做，记 SKIPPED
        self.delete_outcomes: dict[SyncStep, StepOutcome] = {
            s: (StepOutcome.PENDING if self.delete_ids else StepOutcome.SKIPPED) for s in steps
        }
        self.errors: dict[SyncStep, str] = {}
        self.max_attempts_used = 0

    # ── 记录 ──
    def record_ok(self, step: SyncStep, writes: Sequence[ChunkWrite]) -> None:
        for w in writes:
            if w.id in self.outcomes:
                self.outcomes[w.id][step] = StepOutcome.INDEXED

    def record_failed(self, step: SyncStep, ids: Sequence[str]) -> None:
        for i in ids:
            if i in self.outcomes:
                self.outcomes[i][step] = StepOutcome.FAILED

    def skip_step(self, step: SyncStep) -> None:
        for per in self.outcomes.values():
            per[step] = StepOutcome.SKIPPED
        self.delete_outcomes[step] = StepOutcome.SKIPPED

    # ── 查询 ──
    def pending(self, step: SyncStep) -> list[str]:
        """该步骤下仍需重试/补偿的 chunk（未到终态）。"""
        return [i for i in self.upsert_ids if self.outcomes[i][step] in RETRYABLE]

    def failed(self, step: SyncStep) -> list[str]:
        return [i for i in self.upsert_ids if self.outcomes[i][step] is StepOutcome.FAILED]

    def settled(self, step: SyncStep) -> bool:
        return (all(per[step] in SETTLED for per in self.outcomes.values())
                and self.delete_outcomes[step] in SETTLED)

    # ── 汇总 ──
    @property
    def doc_status(self) -> DocStatus:
        if not self.outcomes and not self.delete_ids:
            return DocStatus("indexed")     # 无增量即完成；「解析后无内容」由 loader/indexer 判定
        values = [o for per in self.outcomes.values() for o in per.values()]
        values += list(self.delete_outcomes.values())
        if all(o in SETTLED for o in values) and any(o is StepOutcome.INDEXED for o in values):
            return DocStatus("indexed")
        if any(o is StepOutcome.INDEXED for o in values):
            return DocStatus("partial")
        return DocStatus("failed")



# ─────────────── 入参规范化（post-delete / normalize incoming） ───────────────
def normalize_plan(upserts: Sequence[ChunkWrite], deletes: Sequence[str]) -> tuple[list[ChunkWrite], list[str]]:
    """去重（同 id 后者覆盖）、按 id 排序（写入顺序确定）、删除优先（防止旧内容复活）。"""
    by_id: dict[str, ChunkWrite] = {}
    for w in upserts:
        by_id[w.id] = w
    del_set = set(deletes)
    return [by_id[i] for i in sorted(by_id) if i not in del_set], sorted(del_set)


def validate_plan(upserts: Sequence[ChunkWrite], steps: Sequence[SyncStep]) -> None:
    """全量写入前的 fail-fast 校验。"""
    for w in upserts:
        if not w.id or not w.doc_id:
            raise ValueError(f"chunk 写入缺 id/doc_id: {w.id!r}")
        if SyncStep.FTS in steps and not w.content.strip():
            raise ValueError(f"chunk {w.id} 无内容，不能写 FTS")
        if SyncStep.VECTOR in steps and not w.embedding:
            raise ValueError(f"chunk {w.id} 缺向量")


async def _default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _run_step(report: SyncReport, step: SyncStep, backend: SyncBackend, upserts: Sequence[ChunkWrite],
                    deletes: Sequence[str], max_attempts: int, backoff: float,
                    sleep: Callable[[float], Awaitable[None]]) -> None:
    attempt = 0
    while True:
        attempt += 1
        report.max_attempts_used = max(report.max_attempts_used, attempt)
        pending_w = [w for w in upserts if report.outcomes[w.id][step] in RETRYABLE]
        pending_d = deletes if report.delete_outcomes[step] in RETRYABLE else ()
        try:
            await backend.apply(pending_w, pending_d)
            report.record_ok(step, pending_w)
            if pending_d:
                report.delete_outcomes[step] = StepOutcome.INDEXED
        except PartialWriteError as e:
            failed = set(e.failed_ids)
            report.record_ok(step, [w for w in pending_w if w.id not in failed])
            report.record_failed(step, [w.id for w in pending_w if w.id in failed])
            if pending_d:                       # PartialWriteError 只针对 upsert，删除视为已完成
                report.delete_outcomes[step] = StepOutcome.INDEXED
            report.errors[step] = str(e)
        except Exception as e:                  # noqa: BLE001 —— 任何后端异常都必须被记录而不是炸掉整轮
            report.record_failed(step, [w.id for w in pending_w])
            if pending_d:
                report.delete_outcomes[step] = StepOutcome.FAILED
            report.errors[step] = f"{type(e).__name__}: {e}"
        if report.settled(step) or attempt >= max_attempts:
            return
        await sleep(backoff * (2 ** (attempt - 1)))


async def sync_chunks(doc_id: str, upserts: Sequence[ChunkWrite], deletes: Sequence[str] = (),
                      backends: Mapping[SyncStep, SyncBackend] | None = None, *,
                      steps: Sequence[SyncStep] = ALL_STEPS, max_attempts: int = 3,
                      backoff: float = 0.5,
                      sleep: Callable[[float], Awaitable[None]] | None = None) -> SyncReport:
    """把一批 chunk 的增量（upsert + delete）同步到 FTS 与向量库，返回逐 chunk 报告。

    幂等：同 (upserts, deletes) 重复调用，后端收到的都是相同 id 的 upsert / delete。
    """
    if max_attempts < 1:
        raise ValueError("max_attempts 必须 >= 1")
    validate_plan(upserts, steps)
    upserts, deletes = normalize_plan(upserts, deletes)
    backends = backends or {}
    report = SyncReport(doc_id, [w.id for w in upserts], deletes, steps)
    sleep = sleep or _default_sleep

    async def run(step: SyncStep) -> None:
        backend = backends.get(step)
        if backend is None:
            report.skip_step(step)
            return
        await _run_step(report, step, backend, upserts, deletes, max_attempts, backoff, sleep)

    await asyncio.gather(*(run(s) for s in steps))
    return report
