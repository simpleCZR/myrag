"""把语料目录灌进知识库（10-1 ⑥）。进程内走 lifespan：真 worker、真解析器、真嵌入——底座由 MODELS_YAML 决定。
fake 底座 = 跑通链路；真底座 = 造真数据集。知识库建库时固化 embed_model_ver，之后 score 必须用同一底座，否则检索侧拒检。

python -m app.core.eval.corpus_ingest --tenant t-eval --kb 评测语料库（合成） --dir eval/corpus/synthetic [--rebuild]
退出码：0 全部 indexed；1 有 partial / failed / 超时；2 环境或用法错误。"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import sys
import time
from pathlib import Path

from sqlalchemy import select

from app.core.db import session_scope
from app.core.db.models import DocStatus, Document, KnowledgeBase
from app.core.queue import get_queue
from app.core.services import documents as doc_service
from app.core.services import kb as kb_service
from app.lifespan import lifespan
from app.storage import get_object_store

IN_FLIGHT = (DocStatus.uploading, DocStatus.parsing, DocStatus.indexing)


async def ingest(tenant: str, kb_name: str, dir_: Path, *, rebuild: bool, timeout: float) -> dict:
    files = sorted(p for p in dir_.glob("*.txt") if p.is_file())
    if not files:
        raise FileNotFoundError(f"目录里没有 .txt: {dir_}")
    async with lifespan(None):
        store, queue = get_object_store(), get_queue()
        async with session_scope(tenant) as session:
            old = (await session.execute(select(KnowledgeBase).where(KnowledgeBase.name == kb_name))).scalars().first()
        if old is not None:
            if not rebuild:
                raise RuntimeError(f"知识库已存在: {kb_name!r}，加 --rebuild 删除后重建")
            deadline = time.monotonic() + 90
            while True:  # 上次被掐断的文档停在中间状态：启动对账会重新入队，worker 处理完才删得掉
                try:
                    await kb_service.delete_kb(tenant, old.id, deleted_by=None, store=store)
                    break
                except kb_service.KbInFlight as e:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"知识库里仍有 {len(e.doc_ids)} 篇文档卡在入库中，90 秒内没处理完：先等 worker 或手工清理") from e
                    await asyncio.sleep(2)
        model_ver = kb_service.current_embed_model_ver()
        async with session_scope(tenant) as session:
            kb = await kb_service.create_kb(session, name=kb_name, description="评测语料（corpus_ingest 灌入）",
                                           embed_model_ver=model_ver)
            kb_id = kb.id
        names: dict[str, str] = {}
        for path in files:  # 走服务层（查重 → 存原件 → 建行 → 入队），和 POST /api/v1/documents 同一条链
            data = path.read_bytes()
            info = await doc_service.upload_document(tenant, kb_id=kb_id, filename=path.name, mime_type="text/plain",
                                                    data=data, content_hash=hashlib.sha256(data).hexdigest(),
                                                    force=False, store=store, queue=queue)
            names[info["doc_id"]] = path.name
        print(f"uploaded {len(names)} docs -> kb {kb_id}; waiting for the worker", flush=True)
        deadline = time.monotonic() + timeout
        last = 0.0
        while True:
            async with session_scope(tenant) as session:
                rows = (await session.execute(select(Document.id, Document.status)
                                              .where(Document.kb_id == kb_id))).all()
            status = {str(i): s.value for i, s in rows}
            pending = sorted(d for d, s in status.items()
                             if s in (DocStatus.uploading.value, DocStatus.parsing.value, DocStatus.indexing.value))
            now = time.monotonic()
            if not pending or now > deadline:
                break
            if now - last >= 5:  # 输出被重定向时也要看得到它在动
                last = now
                print(f"progress: indexed={sum(s == DocStatus.indexed.value for s in status.values())}/{len(status)} in_flight={len(pending)}", flush=True)
            await asyncio.sleep(0.5)
        bad = {names[d]: s for d, s in status.items() if s != DocStatus.indexed.value}
        return {"kb_id": str(kb_id), "model_ver": model_ver, "docs": len(status),
                "pending": [names[d] for d in pending], "bad": bad}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.core.eval.corpus_ingest", description="把语料目录灌进知识库")
    p.add_argument("--tenant", required=True)
    p.add_argument("--kb", required=True, help="知识库名（本租户内唯一）")
    p.add_argument("--dir", type=Path, default=Path("eval/corpus/synthetic"))
    p.add_argument("--rebuild", action="store_true", help="库已存在时先删除再重建")
    p.add_argument("--timeout", type=float, default=600, help="等全部文档入库完成的秒数")
    a = p.parse_args(argv)
    try:
        r = asyncio.run(ingest(a.tenant, a.kb, a.dir, rebuild=a.rebuild, timeout=a.timeout))
    except (RuntimeError, FileNotFoundError, kb_service.KbInFlight) as e:
        print(f"灌入失败：{e}", file=sys.stderr)
        return 2
    print(f"kb={r['kb_id']} model_ver={r['model_ver']} docs={r['docs']} bad={len(r['bad'])}")
    for name, s in sorted(r["bad"].items()):
        print(f"  {s:<8} {name}")
    if r["pending"]:
        print(f"超时未完成 {len(r['pending'])} 篇：{r['pending'][:5]}（调大 --timeout）", file=sys.stderr)
    return 0 if not r["bad"] else 1


if __name__ == "__main__":
    sys.exit(main())