"""build_golden 的解析层（10-1 ⑥）：真 PG + RLS 会话里按名字/锚点把标注解析成 chunk id。
锚点恰好一块才过：0 块、2 块、文档没入库完、文档/知识库不存在都拒绝。fake 底座、不碰嵌入——解析只读 PG。"""
import asyncio
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import delete
from sqlalchemy import select

from app.core.db import session_scope
from app.core.db.engine import dispose_engine, init_engine
from app.core.db.models import Chunk, ChunkType, DocStatus, Document, KnowledgeBase
from app.core.eval import build_golden as bg
from app.core.eval.golden import dump_golden, load_golden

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

TENANT = "t-eval-spec"
KB = "spec-kb"
A = ["关于锚点句甲的说明：报销上限是一千二百元，适用于全部人员。",
     "含通配符的锚点句乙：完成度 100%_达标 即视为通过。",          # % 和 _ 是 LIKE 通配符：autoescape 要生效
     "无关段落丙：这里没有任何标注锚点。"]
B = ["另一篇文档也提到锚点句甲，但锚点只在条目指定的文档内解析。"]
C = ["正在解析的占位文本。"]
D = ["重复锚点出现第一次。", "重复锚点出现第二次。"]                  # 同一文档两块都含锚点 → 歧义


KB2 = "spec-kb-2"  # 先于 KB 建库、与 a.txt 同名：复现「同租户两库同名文件」
B2 = ["第二库的同名文档也提到锚点句甲：这块属于 spec-kb-2。"]


async def _cleanup() -> None:
    async with session_scope(TENANT) as s:
        await s.execute(delete(Document).where(Document.tenant_id == TENANT))
        await s.execute(delete(KnowledgeBase).where(KnowledgeBase.tenant_id == TENANT))


async def _seed() -> dict[str, str]:
    ids: dict[str, str] = {}
    async with session_scope(TENANT) as s:
        kb2 = KnowledgeBase(name=KB2, embed_model_ver="fake-v1")
        s.add(kb2)
        await s.flush()
        ids["kb2"] = str(kb2.id)
        kb = KnowledgeBase(name=KB, embed_model_ver="fake-v1")
        s.add(kb)
        await s.flush()
        ids["kb"] = str(kb.id)
        for name, contents, status, owner in (("a.txt", B2, DocStatus.indexed, kb2), ("a.txt", A, DocStatus.indexed, kb), ("b.txt", B, DocStatus.indexed, kb),
                                       ("c.txt", C, DocStatus.indexing, kb), ("d.txt", D, DocStatus.indexed, kb)):
            doc = Document(tenant_id=TENANT, kb_id=owner.id, filename=name, storage_key=f"{TENANT}/x2/{name}" if owner is kb2 else f"{TENANT}/x/{name}",
                           mime_type="text/plain", size_bytes=100, content_hash=uuid.uuid4().hex * 2, status=status)
            s.add(doc)
            await s.flush()
            ids[name + ("@2" if owner is kb2 else "")] = str(doc.id)
            for n, content in enumerate(contents):
                chunk = Chunk(tenant_id=TENANT, doc_id=doc.id, chunk_type=ChunkType.text, kind="child", seq=n, content=content)
                s.add(chunk)
                await s.flush()
                ids[f"{name}{'@2' if owner is kb2 else ''}#{n}"] = str(chunk.id)
    return ids


@pytest.fixture
def world():
    init_engine()
    loop = asyncio.new_event_loop()  # 一夹具一循环：asyncpg 连接绑定创建它的循环
    run = loop.run_until_complete
    run(_cleanup())  # 上次异常退出留下的残局
    ids = run(_seed())

    async def resolve(kb_name: str, raw_items: list[dict]) -> list:
        _, _, items = bg.parse_spec({"tenant": TENANT, "kb": kb_name, "items": raw_items})
        async with session_scope(TENANT) as session:
            return await bg.resolve_items(session, kb_name, items)
    yield SimpleNamespace(resolve=lambda k, i: run(resolve(k, i)), ids=ids)
    run(_cleanup())
    run(dispose_engine())
    loop.close()


def item(item_id: str, doc: str, anchors: list[str] | None = None) -> dict:
    out = {"id": item_id, "query": f"q-{item_id}", "doc": doc, "tags": ["keyword"], "route": "rag", "note": ""}
    return {**out, "anchors": anchors} if anchors is not None else out


def test_resolve_matches_exactly_one_chunk_and_round_trips(world, tmp_path):
    got = world.resolve(KB, [item("a1", "a.txt", ["锚点句甲"]), item("a2", "a.txt", ["100%_达标"]),
                             item("b1", "b.txt", ["锚点句甲"]), item("a3", "a.txt")])
    ids = world.ids
    assert [r.relevant_chunk_ids for r in got] == [(ids["a.txt#0"],), (ids["a.txt#1"],), (ids["b.txt#0"],), ()]
    assert got[0].relevant_doc_ids == (ids["a.txt"],) and got[3].relevant_doc_ids == (ids["a.txt"],)
    assert all(r.kb_ids == (ids["kb"],) for r in got)
    out = tmp_path / "g.jsonl"
    assert dump_golden(got, out) == 4 and [i.id for i in load_golden(out)] == ["a1", "a2", "b1", "a3"]


def test_resolve_rejects_ambiguous_unfinished_and_missing(world):
    with pytest.raises(bg.SpecError, match="命中 2 块"):
        world.resolve(KB, [item("x", "d.txt", ["重复锚点"])])
    with pytest.raises(bg.SpecError, match="命中 0 块"):
        world.resolve(KB, [item("x", "a.txt", ["不存在的锚点"])])
    with pytest.raises(bg.SpecError, match="入库没完成"):
        world.resolve(KB, [item("x", "c.txt", ["正在解析"])])
    with pytest.raises(bg.SpecError, match="文档不存在"):
        world.resolve(KB, [item("x", "zz.txt")])
    with pytest.raises(bg.SpecError, match="知识库不存在"):
        world.resolve("nope", [item("x", "a.txt")])


def test_resolve_scopes_doc_lookup_to_kb(world):
    """回归：同租户两个库有同名文件（spec-kb-2 先建）。gold 必须是目标库 a.txt 的块，不能是另一个库的。"""
    ids = world.ids
    assert ids["a.txt@2"] != ids["a.txt"], "夹具应造出两份同名文档"
    got = world.resolve(KB, [item("a1", "a.txt", ["锚点句甲"])])
    assert got[0].relevant_chunk_ids == (ids["a.txt#0"],)
    assert got[0].kb_ids == (ids["kb"],) and got[0].relevant_doc_ids == (ids["a.txt"],)
    got2 = world.resolve(KB2, [item("a9", "a.txt", ["锚点句甲"])])
    assert got2[0].kb_ids == (ids["kb2"],) and got2[0].relevant_chunk_ids == (ids["a.txt@2#0"],)
