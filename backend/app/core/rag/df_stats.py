"""每租户 df 统计（a′，§9.4）：ts_stat(tsv) 物化到 fts_df_stats。读写都经 session_scope(tenant_id)。

口径：df = 含该词元的子块数 = ts_stat 的 ndistinct；N = kind='child' 的行数。tsv 由 header_seg(A) +
content_seg(B) 生成（models.Chunk 的生成列），标题词也在统计里——打分是否计入见 §9.6，本模块不取舍。
读（get_stats）：无行 → 请求内同步算一次，失败抛 DfStatsUnavailable（调用方回退池序 + degraded）；
  stale → 先返回旧统计并后台刷新一次（stale-while-revalidate）；刷新失败只记日志，下次请求再触发。
写（refresh）：事务内先 pg_advisory_xact_lock(hashtext(租户)) 再读一次 stale 双检——并发只算一回。
标记（mark_stale）：幂等、永不抛；挂在 indexer.index() 终点与 delete_document 事务之后，不进 sync_chunks。
运维：python -m app.core.rag.df_stats [tenant_id] 全量 / 单租户重建。
"""
from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert

from app.core.db.engine import dispose_engine, init_engine, session_scope
from app.core.db.models import FtsDfStat

logger = logging.getLogger(__name__)


class DfStatsUnavailable(RuntimeError):
    """没有任何可用统计（无行且请求内计算失败）。调用方回退池序并记 degraded。"""


@dataclass(frozen=True)
class DfStats:
    ndf: dict[str, int]          # 词元 → 含该词元的子块数
    ndoc: int                    # 子块总数 N
    stale: bool                  # True = 旧值，后台待刷/在刷


_inflight: set[str] = set()      # 正在后台刷新的租户：同一租户同时只排一个任务
_tasks: set = set()              # 持有任务引用，防被回收

_LOCK = text("select pg_advisory_xact_lock(hashtext('fts_df_stats:' || :t))")
_COUNT = text("select count(*) from chunks where tenant_id = :t and kind = 'child'")
_MARK = text("update fts_df_stats set stale = true where tenant_id = :t")
_ALL_TENANTS = text("select distinct tenant_id from chunks where kind = 'child' order by 1")


def _ts_stat_query(tenant_id: str) -> str:
    """ts_stat(query) 的 query 是字符串字面量，不吃绑定参数：租户 id 拼进去，单引号按 SQL 规则双写。"""
    return f"select tsv from chunks where tenant_id = '{tenant_id.replace(chr(39), chr(39) * 2)}' and kind = 'child'"


def _stats_of(row: FtsDfStat) -> DfStats:
    return DfStats({str(k): int(v) for k, v in (row.df or {}).items()}, int(row.ndoc_total), bool(row.stale))


async def _row(tenant_id: str) -> FtsDfStat | None:
    async with session_scope(tenant_id) as s:
        return (await s.execute(select(FtsDfStat).where(FtsDfStat.tenant_id == tenant_id))).scalar_one_or_none()


async def mark_stale(tenant_id: str) -> None:
    """标 stale：幂等、永不抛。无行时不建行——首次 refresh 自然会算。"""
    try:
        async with session_scope(tenant_id) as s:
            await s.execute(_MARK, {"t": tenant_id})
    except Exception as e:  # noqa: BLE001 —— 标记失败不能影响入库/删除主流程
        logger.warning("fts_df mark_stale failed tenant=%s: %s: %s", tenant_id, type(e).__name__, e)


async def refresh(tenant_id: str) -> tuple[int, int]:
    """重算并 upsert，返回 (ndoc, 词元数)。advisory 事务锁 + stale 双检：并发/后台重复调用只算一回。"""
    async with session_scope(tenant_id) as s:
        await s.execute(_LOCK, {"t": tenant_id})
        row = (await s.execute(select(FtsDfStat).where(FtsDfStat.tenant_id == tenant_id))).scalar_one_or_none()
        if row is not None and not row.stale:
            return int(row.ndoc_total), len(row.df or {})        # 别人刚刷过
        ndoc = int((await s.execute(_COUNT, {"t": tenant_id})).scalar() or 0)
        lex = (await s.execute(text("select * from ts_stat(:q)"), {"q": _ts_stat_query(tenant_id)})).all()
        df = {str(w): int(n) for w, n, _ in lex}
        stmt = insert(FtsDfStat).values(tenant_id=tenant_id, ndoc_total=ndoc, df=df, built_at=func.now(), stale=False)
        await s.execute(stmt.on_conflict_do_update(
            index_elements=[FtsDfStat.tenant_id],
            set_={"ndoc_total": ndoc, "df": df, "built_at": func.now(), "stale": False}))
        return ndoc, len(df)


async def _refresh_bg(tenant_id: str) -> None:
    try:
        await refresh(tenant_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("fts_df 后台刷新失败 tenant=%s: %s: %s（stale 保留，下次请求再触发）",
                       tenant_id, type(e).__name__, e)
    finally:
        _inflight.discard(tenant_id)


async def get_stats(tenant_id: str) -> DfStats:
    """读统计。无行 → 同步算；stale → 旧值 + 后台刷一次；仍拿不到 → DfStatsUnavailable。"""
    row = await _row(tenant_id)
    if row is None:
        try:
            await refresh(tenant_id)
        except Exception as e:  # noqa: BLE001
            raise DfStatsUnavailable(f"df 统计缺失且计算失败: {type(e).__name__}: {e}") from e
        row = await _row(tenant_id)
        if row is None:                                        # 理论上到不了；到了就不装作有统计
            raise DfStatsUnavailable("df 统计缺失且计算后仍无行")
        return _stats_of(row)
    if row.stale and tenant_id not in _inflight:
        _inflight.add(tenant_id)
        try:
            task = asyncio.create_task(_refresh_bg(tenant_id))  # 任务有自己的上下文副本，不碰请求的租户
            _tasks.add(task)
            task.add_done_callback(_tasks.discard)
        except RuntimeError:                                   # 没有运行中的事件循环（同步脚本）
            _inflight.discard(tenant_id)
            await refresh(tenant_id)
            row = await _row(tenant_id)
            if row is None:
                raise DfStatsUnavailable("df 统计刷新后仍无行")
    return _stats_of(row)


async def rebuild(tenant_id: str | None = None) -> None:
    """运维补缺：逐个调用 refresh——只对没有统计行（或已过期）的租户计算，已有且未过期的行不重算；
    口径变更需先删行再跑。全租户（有子块的）或单租户，逐个打印 ndoc / 词元数。
    列租户用迁移账号：系统级会话没有 RLS 上下文，普通账号列不出任何行。"""
    if tenant_id:
        tenants = [tenant_id]
    else:
        from sqlalchemy.ext.asyncio import create_async_engine
        from app.core.config.settings import get_settings
        eng = create_async_engine(get_settings().database.migration_url)
        try:
            async with eng.connect() as conn:
                tenants = [r[0] for r in (await conn.execute(_ALL_TENANTS)).all()]
        finally:
            await eng.dispose()
    for t in tenants:
        ndoc, nlex = await refresh(t)
        print(f"{t}\tndoc={ndoc}\tlexemes={nlex}")


if __name__ == "__main__":  # python -m app.core.rag.df_stats [tenant_id]
    async def _main() -> None:
        init_engine()
        try:
            await rebuild(sys.argv[1] if len(sys.argv) > 1 else None)
        finally:
            await dispose_engine()  # 与 rebuild 同一个 loop：分两个 asyncio.run 关不掉上一个 loop 的连接池

    asyncio.run(_main())
