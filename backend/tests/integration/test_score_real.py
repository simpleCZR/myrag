"""评测的真实接线（10-1 ④b）：生产 build_retriever(tenant) → 真 PG FTS（RLS 会话）+ 真 Chroma + fake 嵌入器。

需要本机 PG 和 chromadb，缺一就整文件跳过并写明原因。conftest 已把 MODELS_YAML 钉到 fake 底座：
embedder 64 维、model_ver=fake-v1、reranker 未配置——多候选查询必带 rerank_unavailable 降级，
这正是要钉的口径：rerank 没发生是「没配」，报告里 capabilities 说得清。"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("chromadb")

from sqlalchemy import delete, text  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402

from app.core.config.settings import get_settings  # noqa: E402
from app.core.db import models  # noqa: E402, F401  注册全部表
from app.core.db import session_scope  # noqa: E402
from app.core.db.engine import dispose_engine, init_engine  # noqa: E402
from app.core.db.models import Chunk, ChunkType, Document, KnowledgeBase  # noqa: E402
from app.core.eval.gate import gate  # noqa: E402
from app.core.eval.golden import GoldenItem  # noqa: E402
from app.core.eval.runner import run_golden  # noqa: E402
from app.core.models import factory  # noqa: E402
from app.core.rag import assembly  # noqa: E402
from app.core.rag.embedders import service as embed_service  # noqa: E402
from app.core.rag.embedders.service import TextEmbeddingService  # noqa: E402
from app.core.rag.vectorstore.base import VectorItem  # noqa: E402
from app.core.rag.vectorstore.chroma_store import ChromaVectorStore  # noqa: E402


def _pg_reachable() -> bool:
    async def probe() -> None:
        engine = create_async_engine(get_settings().database.url)
        try:
            async with engine.connect() as conn:
                await conn.execute(text("select 1"))
        finally:
            await engine.dispose()
    try:
        asyncio.run(probe())
    except Exception:  # noqa: BLE001
        return False
    return True


if not _pg_reachable():
    pytest.skip("需要本机 PG：settings.database.url 不可达", allow_module_level=True)

TENANT = "t-eval-real-1"  # 专用租户：夹具进入和退出都清
N = 10                    # 10 条评测，每条 1 个相关 chunk + 4 个干扰 chunk
VER = "fake-v1"           # 与 models.fake.yaml 的 text_embedding.model_ver 一致


def _boom(*_a, **_k):
    raise RuntimeError("vector store unavailable (test)")


async def _cleanup() -> None:
    async with session_scope(TENANT) as s:
        await s.execute(delete(Document).where(Document.tenant_id == TENANT))
        await s.execute(delete(Chunk).where(Chunk.tenant_id == TENANT))
        await s.execute(delete(KnowledgeBase).where(KnowledgeBase.tenant_id == TENANT))

async def _seed(kb: uuid.UUID, chroma_cfg) -> list[tuple[uuid.UUID, str, str]]:
    """10 个文档 × 5 个 child 块：第 i 个文档的第 1 块含 evaltok{i}，是第 i 条评测的相关 chunk。
    ASCII 词元，jieba 不拆；content_seg 由 Chunk 监听器派生，tsv 是生成列。"""
    rel: list[tuple[uuid.UUID, str, str]] = []
    async with session_scope(TENANT) as s:
        s.add(KnowledgeBase(id=kb, tenant_id=TENANT, name="eval-real", embed_model_ver=VER))
        await s.flush()
        for i in range(N):
            doc = Document(tenant_id=TENANT, kb_id=kb, filename=f"d{i}.txt", storage_key=f"eval/{i}",
                          mime_type="text/plain", size_bytes=1, content_hash=f"h{i}")
            s.add(doc)
            await s.flush()
            for j in range(5):
                cid = uuid.uuid4()
                tok = f"evaltok{i}" if j == 0 else f"noisetok{i}{j}"
                s.add(Chunk(id=cid, tenant_id=TENANT, doc_id=doc.id, chunk_type=ChunkType.text,
                            kind="child", seq=j, content=f"{tok} paragraph for retrieval test",
                            metadata_={"header_path": "t"}))
                if j == 0:
                    rel.append((cid, str(doc.id), tok))
    store = ChromaVectorStore.from_settings(chroma_cfg, VER)  # 全新目录：不碰本机的 /data/chroma
    svc = TextEmbeddingService.from_components()
    items = []
    for cid, doc_id, tok in rel:  # 只给相关块写向量；id = chunks.id，与 FTS 路同值才能跨路去重
        content = f"{tok} paragraph for retrieval test"
        items.append(VectorItem(id=str(cid), embedding=(await svc.embed([content]))[0], metadata={
            "doc_id": doc_id, "kb_id": str(kb), "content": content,
            "text_offset": (0, len(content)), "parent_seq": None}))
    assert await store.upsert_many(items) == N
    return rel


def _golden(kb: uuid.UUID, rel) -> list[GoldenItem]:
    return [GoldenItem(f"q{i}", tok, (str(kb),), (str(cid),), (), "rag", ("keyword",))
            for i, (cid, _, tok) in enumerate(rel)]


@pytest.fixture
def world(tmp_path, monkeypatch):
    chroma_cfg = SimpleNamespace(mode="embedded", persist_dir=str(tmp_path / "chroma"))
    monkeypatch.setattr(assembly, "get_settings", lambda: SimpleNamespace(chroma=chroma_cfg))
    # get_gpu_manager() 是模块级单例，内部 asyncio 原语绑定首个循环；夹具一循环一换它就死在上个循环里
    # gpu.enabled=False 时槽位本就是空操作：这里一律不给 GPU 管理器
    monkeypatch.setattr(embed_service, "get_gpu_manager", lambda: None)
    monkeypatch.setattr(assembly, "get_gpu_manager", lambda: None)
    init_engine()                      # session_scope 要的全局工厂：lifespan 才会建，这里自己建
    loop = asyncio.new_event_loop()  # one loop per fixture: asyncpg connections bind to their loop
    run = loop.run_until_complete
    run(_cleanup())  # 上次异常退出留下的残局
    kb = uuid.uuid4()
    rel = run(_seed(kb, chroma_cfg))
    yield SimpleNamespace(golden=_golden(kb, rel), run=run)
    run(_cleanup())
    run(dispose_engine())
    loop.close()


def _run_eval(run, items):
    async def go():
        caps = factory.capability_report()
        r = assembly.build_retriever(TENANT)  # 生产装配：不注入任何东西
        assert r is not None, "装配失败：fake 底座 + 真 PG/Chroma 下 build_retriever 必须装得上"
        report = await run_golden(r, items, k=5, meta={"tenant_id": TENANT, "capabilities": caps})
        return report, factory.capability_report()
    return run(go())  # Chroma 客户端与检索在同一事件循环


def test_real_assembly_recall_and_visible_degradation(world):
    report, caps_after = _run_eval(world.run, world.golden)
    s = report.summary()
    assert (s["n"], s["failed"], s["recall_chunk"]) == (N, 0, 1.0)
    assert s["degraded_rate"] == 1.0 and s["rerank_rate"] == 0.0
    for r in report.items:
        assert r.ok and any(d.startswith("rerank_unavailable") for d in r.degraded), r
        assert not any(d.startswith(("fts_failed", "vector_failed")) for d in r.degraded), r
    assert report.meta["capabilities"]["reranker"] == "missing:not configured"
    assert caps_after["text_embedding"] == "ok"
    assert caps_after["reranker"] == "missing:not configured"  # 跑前跑后都没配：不是「装不上」
    v = gate(report, min_n=N)
    assert v.passed is True and v.code == 0 and v.reasons == ()


def test_vector_down_still_passes_with_visible_degradation(world, monkeypatch):
    monkeypatch.setattr(ChromaVectorStore, "from_settings", _boom)  # 装不上 → _NoVector → 只走关键词路
    report, _ = _run_eval(world.run, world.golden)
    s = report.summary()
    assert (s["n"], s["failed"], s["recall_chunk"], s["degraded_rate"]) == (N, 0, 1.0, 1.0)
    for r in report.items:
        assert any(d.startswith("vector_failed: RuntimeError") for d in r.degraded), r
    assert gate(report, min_n=N).passed is True  # 一路挂但有结果：不拦闸，报告里看得见


def test_both_roads_down_is_inconclusive_not_fail(world, monkeypatch):
    monkeypatch.setattr(ChromaVectorStore, "from_settings", _boom)

    def _no_pg(*_a, **_k):
        raise RuntimeError("pg unavailable (test)")
    monkeypatch.setattr(assembly, "session_scope", _no_pg)  # 只影响本文件的装配；PG 仍用于夹具
    report, _ = _run_eval(world.run, world.golden)
    s = report.summary()
    assert s["failed"] == N and s["recall_chunk"] is None
    assert all(r.error and r.error.startswith("RetrievalUnavailable") for r in report.items)
    v = gate(report, min_n=N)
    assert v.passed is None and v.code == 2  # 基础设施问题不是召回差（红线 18）
    assert v.reasons[0].startswith("检索失败率过高") and "没有可判定的召回" in v.reasons[1]