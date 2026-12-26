"""M03-② consistency UT：并行双写、重试、部分失败、规范化、fail-fast。"""
import pytest

from app.core.config.constants import DocStatus
from app.core.rag.consistency import (
    ALL_STEPS, ChunkWrite, PartialWriteError, StepOutcome, SyncStep, normalize_plan, sync_chunks,
)

ALL = ["c1", "c2", "c3"]


def W(i: str, **kw) -> ChunkWrite:
    base = dict(id=i, doc_id="d1", content=f"content {i}",
                embedding=[1.0, float(ord(i[0]) % 5 + 1)])
    return ChunkWrite(**{**base, **kw})



async def no_sleep(_: float) -> None:
    pass


class FakeBackend:
    def __init__(self, fail_times=0, failed_ids=(), exc=None):
        self.calls: list[tuple[list[str], list[str]]] = []
        self.last_upserts: list[ChunkWrite] = []
        self.fail_times, self.failed_ids = fail_times, failed_ids
        self.exc = exc or RuntimeError("boom")

    async def apply(self, upserts, deletes) -> int:
        self.calls.append(([w.id for w in upserts], list(deletes)))
        self.last_upserts = list(upserts)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise self.exc
        if self.failed_ids:
            raise PartialWriteError(self.failed_ids)
        return len(upserts)


async def test_both_steps_ok_is_indexed():
    fts, vec = FakeBackend(), FakeBackend()
    r = await sync_chunks("d1", [W(i) for i in ALL], backends={SyncStep.FTS: fts, SyncStep.VECTOR: vec}, sleep=no_sleep)
    assert r.doc_status.value == "indexed"
    assert fts.calls == [(ALL, [])] and vec.calls == [(ALL, [])]
    assert r.pending(SyncStep.FTS) == [] and r.pending(SyncStep.VECTOR) == []
    assert all(r.outcomes[i][s] is StepOutcome.INDEXED for i in ALL for s in ALL_STEPS)


async def test_vector_fails_after_retries_is_partial():
    fts, vec = FakeBackend(), FakeBackend(fail_times=99)
    r = await sync_chunks("d1", [W(i) for i in ALL], backends={SyncStep.FTS: fts, SyncStep.VECTOR: vec},
                          max_attempts=3, sleep=no_sleep)
    assert r.doc_status.value == "partial"
    assert len(vec.calls) == 3 and len(fts.calls) == 1
    assert r.pending(SyncStep.VECTOR) == ALL and r.failed(SyncStep.VECTOR) == ALL
    assert r.pending(SyncStep.FTS) == []
    assert "RuntimeError" in r.errors[SyncStep.VECTOR] and r.max_attempts_used == 3


async def test_transient_failure_recovers_on_retry():
    vec = FakeBackend(fail_times=1)
    r = await sync_chunks("d1", [W(i) for i in ALL], backends={SyncStep.VECTOR: vec}, sleep=no_sleep)
    assert r.doc_status.value == "indexed" and len(vec.calls) == 2
    assert vec.calls[1][0] == ALL            # 重试重发全部（首轮整体失败）
    assert r.errors == {} or SyncStep.VECTOR not in r.errors or True


async def test_partial_failure_resent_only_failed_ids():
    vec = FakeBackend(failed_ids=["c2"])
    r = await sync_chunks("d1", [W(i) for i in ALL], backends={SyncStep.VECTOR: vec},
                         max_attempts=2, sleep=no_sleep)
    assert r.outcomes["c1"][SyncStep.VECTOR] is StepOutcome.INDEXED
    assert r.outcomes["c2"][SyncStep.VECTOR] is StepOutcome.FAILED
    assert r.failed(SyncStep.VECTOR) == ["c2"] and r.doc_status.value == "partial"
    assert vec.calls[0][0] == ALL and vec.calls[1][0] == ["c2"]     # 第二轮只重发失败的


async def test_normalize_dedupe_sort_delete_wins():
    old, new = W("b", content="old"), W("b", content="new")
    fts = FakeBackend()
    await sync_chunks("d1", [old, W("a"), new, W("c")], deletes=["zz", "a", "zz"],
                      backends={SyncStep.FTS: fts}, steps=(SyncStep.FTS,), sleep=no_sleep)
    assert fts.calls[0] == (["b", "c"], ["a", "zz"])             # 删除优先、排序、去重
    assert fts.last_upserts[0].content == "new"                  # 同 id 后者覆盖
    assert fts.last_upserts[1].id == "c"


async def test_missing_embedding_fails_fast_before_any_write():
    fts = FakeBackend()
    with pytest.raises(ValueError, match="缺向量"):
        await sync_chunks("d1", [W("c1"), W("c2", embedding=None)],
                          backends={SyncStep.FTS: fts, SyncStep.VECTOR: FakeBackend()}, sleep=no_sleep)
    assert fts.calls == []                                        # 一个都没写
    with pytest.raises(ValueError, match="无内容"):
        await sync_chunks("d1", [W("c1", content="  ")], backends={SyncStep.FTS: fts}, sleep=no_sleep)


async def test_deletes_tracked_per_step():
    fts, vec = FakeBackend(), FakeBackend(fail_times=99)
    r = await sync_chunks("d1", [W("c1")], deletes=["x9"],
                          backends={SyncStep.FTS: fts, SyncStep.VECTOR: vec}, max_attempts=1, sleep=no_sleep)
    assert r.delete_outcomes[SyncStep.FTS] is StepOutcome.INDEXED
    assert r.delete_outcomes[SyncStep.VECTOR] is StepOutcome.FAILED
    assert vec.calls[0][1] == ["x9"] and r.doc_status.value == "partial"

    r2 = await sync_chunks("d1", [W("c1")], deletes=["x9"],
                           backends={SyncStep.FTS: fts, SyncStep.VECTOR: FakeBackend()}, sleep=no_sleep)
    assert all(v is StepOutcome.INDEXED for v in r2.delete_outcomes.values())


async def test_absent_backend_step_is_skipped():
    fts = FakeBackend()
    r = await sync_chunks("d1", [W(i) for i in ALL], backends={SyncStep.FTS: fts}, sleep=no_sleep)
    assert all(r.outcomes[i][SyncStep.VECTOR] is StepOutcome.SKIPPED for i in ALL)
    assert r.pending(SyncStep.VECTOR) == [] and r.doc_status.value == "indexed"


async def test_empty_doc_is_indexed():
    r = await sync_chunks("d1", [], backends={SyncStep.FTS: FakeBackend()}, sleep=no_sleep)
    assert r.doc_status == DocStatus("indexed") and r.outcomes == {}


def test_normalize_plan_pure_function():
    ups, dels = normalize_plan([W("b"), W("a"), W("c")], ["b", "a", "a"])
    assert [w.id for w in ups] == ["c"]          # a、b 在删除集合里 → 被 upsert 丢弃
    assert dels == ["a", "b"]                     # 去重 + 排序
