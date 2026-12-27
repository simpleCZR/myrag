"""启动对账（需要 PG 运行）：跨租户扫描中间状态的文档并重新入队。"""
from types import SimpleNamespace
import asyncio
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db.models import DocStatus
from app.core.queue import QueueFull
from app.core.services.reconcile import REPLAYABLE, requeue_stuck

TENANTS = ("rc-t1", "rc-t2")
# (租户, 状态, updated_at 距今的小时数)。indexed 和 failed 是终态，不应被重新入队。
PLAN = [
    ("rc-t1", DocStatus.uploading, 2), ("rc-t1", DocStatus.parsing, 2),
    ("rc-t1", DocStatus.indexing, 2), ("rc-t1", DocStatus.indexed, 2),
    ("rc-t1", DocStatus.failed, 2), ("rc-t1", DocStatus.partial, 2),
    ("rc-t2", DocStatus.parsing, 2), ("rc-t2", DocStatus.partial, 2),
]
EXPECTED = 6                     # PLAN 里处于 REPLAYABLE 状态的条数


class Recorder:
    """假的入队函数：记录收到的任务；capacity 用来模拟队列满。"""

    def __init__(self, capacity: int | None = None) -> None:
        self.jobs = []
        self.capacity = capacity

    async def __call__(self, job) -> None:
        if self.capacity is not None and len(self.jobs) >= self.capacity:
            raise QueueFull("full")
        self.jobs.append(job)


def _url() -> str:
    return get_settings().database.migration_url


async def _run(sql: str, params: dict) -> None:
    engine = create_async_engine(_url())
    try:
        async with engine.begin() as conn:
            await conn.execute(text(sql), params)
    finally:
        await engine.dispose()


async def _cleanup() -> None:
    tenants = {"t": list(TENANTS)}
    await _run("delete from documents where tenant_id = any(:t)", tenants)
    await _run("delete from knowledge_bases where tenant_id = any(:t)", tenants)


async def _seed(recent_id: uuid.UUID) -> None:
    """两个租户各建一个知识库，文档覆盖全部状态。"""
    engine = create_async_engine(_url())
    try:
        async with engine.begin() as conn:
            kb_ids = {}
            for t in TENANTS:
                kb_ids[t] = (await conn.execute(text(
                    "insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver)"
                    " values (gen_random_uuid(), :t, 'rc', '', 'm1') returning id"),
                    {"t": t})).scalar()
            for t, status, hours in PLAN:
                # rc-t1 的 parsing 那条用 recent_id：稍后把它的 updated_at 改成“刚处理过”
                pk = recent_id if (t, status) == ("rc-t1", DocStatus.parsing) else uuid.uuid4()
                await conn.execute(text(
                    "insert into documents(id, tenant_id, kb_id, filename, storage_key, mime_type,"
                    " size_bytes, content_hash, status, error_msg, updated_at)"
                    " values (:id, :t, :kb, 'a.txt', 'k', 'text/plain', 1, :h,"
                    " cast(:s as doc_status), '', now() - :hours * interval '1 hour')"),
                    {"id": pk, "t": t, "kb": kb_ids[t], "h": uuid.uuid4().hex,
                     "s": status.value, "hours": hours})
            await conn.execute(text(
                "update documents set updated_at = now() where id = :id"), {"id": recent_id})
    finally:
        await engine.dispose()


async def _stuck_ids() -> set[str]:
    """直接从库里读出处于 REPLAYABLE 状态的文档 id，作为对账结果的对照。"""
    engine = create_async_engine(_url())
    try:
        async with engine.connect() as conn:
            rows = (await conn.execute(text(
                "select id, status from documents where tenant_id = any(:t)"),
                {"t": list(TENANTS)})).all()
    finally:
        await engine.dispose()
    return {str(r[0]) for r in rows if DocStatus(r[1]) in REPLAYABLE}


@pytest.fixture
def seeded() -> uuid.UUID:
    """准备数据，返回“刚被处理过”的那条文档 id；测试结束后清理。"""
    asyncio.run(_cleanup())                 # 上次异常退出留下的数据先清掉
    recent = uuid.uuid4()
    asyncio.run(_seed(recent))
    yield recent
    asyncio.run(_cleanup())


def _ids(report) -> set[str]:
    return {j.doc_id for j in report.found}


def test_requeue_finds_stuck_docs_across_tenants_and_skips_terminal(seeded) -> None:
    rec = Recorder()
    report = asyncio.run(requeue_stuck(enqueue=rec))
    assert _ids(report) == asyncio.run(_stuck_ids())       # 扫到的和库里的逐条对上
    assert report.enqueued == EXPECTED and report.deferred == 0 and not report.dry_run
    assert {j.tenant_id for j in report.found} == set(TENANTS)
    assert rec.jobs == report.found                         # 扫到的全部入队，顺序一致
    assert str(seeded) in _ids(report)                      # 不传 older_than：刚处理过的也重新入队


def test_dry_run_reports_without_enqueue(seeded) -> None:
    rec = Recorder()
    report = asyncio.run(requeue_stuck(enqueue=rec, dry_run=True))
    assert report.dry_run and len(report.found) == EXPECTED
    assert report.enqueued == 0 and rec.jobs == []


def test_older_than_skips_recently_touched_docs(seeded) -> None:
    report = asyncio.run(requeue_stuck(enqueue=Recorder(), older_than=timedelta(hours=1)))
    assert len(report.found) == EXPECTED - 1 and str(seeded) not in _ids(report)


def test_queue_full_stops_and_reports_deferred(seeded) -> None:
    report = asyncio.run(requeue_stuck(enqueue=Recorder(capacity=2)))
    assert report.enqueued == 2 and report.deferred == EXPECTED - 2

async def test_periodic_requeue_takes_only_stale_in_progress_docs() -> None:
    """定时对账：收“停在中间状态且超窗”的；窗口内的新文档和 partial 都不动。"""
    from datetime import timedelta

    from app.core.queue.reconcile_loop import run_once

    kb = uuid.uuid4()
    stale, fresh, partial = (uuid.uuid4() for _ in range(3))

    async def seed() -> None:
        engine = create_async_engine(_url())
        try:
            async with engine.begin() as conn:
                await conn.execute(text(
                    "insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver)"
                    " values (:kb, 'rc-t3', 'kb', '', 'm1')"), {"kb": kb})
                for doc, status, hours in ((stale, "indexing", 2), (fresh, "parsing", 0.1),
                                           (partial, "partial", 2)):
                    await conn.execute(text(
                        "insert into documents(id, tenant_id, kb_id, filename, storage_key, mime_type,"
                        " size_bytes, content_hash, status, error_msg, updated_at)"
                        " values (:id, 'rc-t3', :kb, 'a.txt', 'k', 'text/plain', 1, :h,"
                        " cast(:s as doc_status), '', now() - :hours * interval '1 hour')"),
                        {"id": doc, "kb": kb, "h": uuid.uuid4().hex, "s": status, "hours": hours})
        finally:
            await engine.dispose()

    async def cleanup() -> None:
        await _run("delete from documents where tenant_id = 'rc-t3'", {})
        await _run("delete from knowledge_bases where tenant_id = 'rc-t3'", {})

    try:
        await cleanup()
        await seed()
        rec = Recorder()
        report = await run_once(SimpleNamespace(enqueue=rec), older_than=timedelta(minutes=30))
        assert [j.doc_id for j in rec.jobs] == [str(stale)]   # 只收 2 小时前停在 indexing 的那条
        assert report is not None and report.enqueued == 1
    finally:
        await cleanup()
