"""feedback 的服务层与差评导出（10-1 ⑥b）：真 PG + RLS。
覆盖写（幂等）、别人的租户 40401、进行中 40001、collect 只取本租户差评、候选补 doc 后过 parse_spec。fake 底座、不碰嵌入。"""
import asyncio
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from sqlalchemy import delete, select

from app.core.config.constants import ErrorCode
from app.core.db import session_scope
from app.core.db.engine import dispose_engine, init_engine
from app.core.db.models import ChatSession, Turn, TurnRoute, TurnStatus
from app.core.eval import feedback_export as fx
from app.core.eval.build_golden import SpecError, parse_spec
from app.core.services import chat as chat_service

pytest.importorskip("asyncpg")


def _pg_reachable() -> bool:
    from app.core.config.settings import get_settings
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    async def probe() -> None:
        engine = create_async_engine(get_settings().database.url)
        try:
            async with engine.connect() as conn:
                await conn.execute(text("select 1"))
        finally:
            await engine.dispose()

    try:
        asyncio.run(probe())
    except Exception:  # noqa: BLE001 —— 任何连接错误都按「PG 不在」处理，原因写进 skip
        return False
    return True


if not _pg_reachable():
    pytest.skip("需要本机 PostgreSQL（settings.database.url）", allow_module_level=True)

TENANT = "t-eval-fb"
OTHER = "t-eval-fb-other"
QUESTION = "  合成差评：差旅住宿费上限是多少？ "
DEGRADED = {"rerank_unavailable": "未配置 reranker"}
CITATIONS = [{"doc_id": "d2"}, {"doc_id": "d1"}, {"doc_id": "d2"}]


async def _cleanup() -> None:
    for t in (TENANT, OTHER):           # 子表先删；RLS 会话只碰得到本租户的行，条件再显式带一遍
        async with session_scope(t) as s:
            await s.execute(delete(Turn).where(Turn.tenant_id == t))
            await s.execute(delete(ChatSession).where(ChatSession.tenant_id == t))


async def _seed() -> dict[str, uuid.UUID]:
    sid, other_sid = uuid.uuid4(), uuid.uuid4()
    ids = {"done": uuid.uuid4(), "running": uuid.uuid4(), "other": uuid.uuid4()}
    async with session_scope(TENANT) as s:
        s.add(ChatSession(id=sid, tenant_id=TENANT))
        s.add_all([
            Turn(id=ids["done"], tenant_id=TENANT, session_id=sid, seq=1, question=QUESTION, answer="答",
                 route=TurnRoute.rag, status=TurnStatus.completed, degraded=DEGRADED, citations=CITATIONS),
            Turn(id=ids["running"], tenant_id=TENANT, session_id=sid, seq=2, question="进行中", status=TurnStatus.running),
        ])
    async with session_scope(OTHER) as s:
        s.add(ChatSession(id=other_sid, tenant_id=OTHER))
        s.add(Turn(id=ids["other"], tenant_id=OTHER, session_id=other_sid, seq=1,
                   question="别的租户的轮次", status=TurnStatus.completed))
    return ids


@pytest.fixture
def world():
    """一夹具一循环：asyncpg 连接绑定创建它的循环——init_engine 后所有协程都经同一个 loop 跑。"""
    init_engine()
    loop = asyncio.new_event_loop()
    run = loop.run_until_complete
    run(_cleanup())                     # 上次异常退出留下的残局
    ids = run(_seed())
    yield SimpleNamespace(run=run, ids=ids)
    run(_cleanup())
    run(dispose_engine())
    loop.close()


def test_feedback_overwrite_then_export(world, tmp_path: Path):
    ids, run, uid = world.ids, world.run, uuid.uuid4()

    async def body():
        up = await chat_service.set_turn_feedback(TENANT, ids["done"], rating="up", comment="第一次", user_id=uid)
        assert up["rating"] == "up" and up["user_id"] == str(uid)
        down = await chat_service.set_turn_feedback(TENANT, ids["done"], rating="down")     # 覆盖 = 幂等
        assert down["rating"] == "down" and down["comment"] is None and down["user_id"] is None
        async with session_scope(TENANT) as s:
            saved = (await s.execute(select(Turn.feedback).where(Turn.id == ids["done"]))).scalar_one()
        assert saved == down
        return await fx.collect(TENANT, limit=10)

    items = run(body())
    assert len(items) == 1
    it = items[0]
    assert it["id"] == f"fb-{ids['done'].hex[:8]}" and it["query"] == QUESTION.strip()
    assert it["doc"] == "" and it["anchors"] == [] and it["route"] == "rag" and it["tags"] == ["feedback"]
    assert "docs=['d1', 'd2']" in it["note"] and "rerank_unavailable" in it["note"]
    out = tmp_path / "candidates.yaml"
    assert fx.dump_candidates(out, tenant=TENANT, kb="k", items=items) == 1
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    with pytest.raises(SpecError):                      # 不补 doc：候选进不了 build_golden
        parse_spec(data)
    data["items"][0]["doc"] = "a.txt"
    tenant, kb, spec_items = parse_spec(data)
    assert (tenant, kb) == (TENANT, "k") and spec_items[0].query == QUESTION.strip()


def test_feedback_rejections_and_tenant_isolation(world):
    ids, run = world.ids, world.run

    async def body():
        with pytest.raises(chat_service.ChatError) as ei:
            await chat_service.set_turn_feedback(TENANT, ids["other"], rating="up")     # 别人的 = 不存在
        assert ei.value.code == ErrorCode.NOT_FOUND
        with pytest.raises(chat_service.ChatError) as ei2:
            await chat_service.set_turn_feedback(TENANT, ids["running"], rating="up")   # 进行中
        assert ei2.value.code == ErrorCode.BAD_PARAM
        assert await fx.collect(TENANT, limit=10) == []                               # 两次拒绝都没写
        assert await fx.collect(OTHER, limit=10) == []                                # 另一租户没差评

    run(body())
