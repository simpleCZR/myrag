"""差评导出（10-1 ⑥b）：turns.feedback.rating == 'down' 的轮次 → golden_spec 候选文件。

候选不是标注：doc / anchors 留空，人工补齐后另存为 spec 才能过 build_golden（parse_spec 拒空 doc）。
不自动入库、不改 spec；query 原样取用户输入（去掉首尾空白）。
用法：python -m app.core.eval.feedback_export --tenant t --kb 库名 [--out eval/golden_spec_candidates.yaml --limit 500]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import yaml
from sqlalchemy import select

from app.core.db import session_scope
from app.core.db.engine import dispose_engine, init_engine
from app.core.db.models import Turn

BACKEND_ROOT = Path(__file__).resolve().parents[3]
HEADER = "# 差评候选（app/core/eval/feedback_export.py 自动生成）：补 doc（必填）/ anchors 后另存为 golden_spec.yaml\n"


def to_item(*, id, question, route, degraded, citations, feedback, created_at) -> dict:
    """一行 Turn → spec 的一个 item（doc/anchors 留空）。route 为空按 rag；citations 里的 doc_id 去重排序进 note。"""
    docs = sorted({str(c.get("doc_id")) for c in (citations or []) if isinstance(c, dict) and c.get("doc_id")})
    r = getattr(route, "value", route) or "rag"
    return {
        "id": f"fb-{id.hex[:8]}",
        "query": question.strip(),
        "doc": "",
        "anchors": [],
        "tags": ["feedback"],
        "route": r,
        "note": (f"turn_id={id} at={created_at.isoformat()} route={r} docs={docs} "
                 f"comment={(feedback or {}).get('comment') or ''} degraded={degraded or {}}"),
    }


async def collect(tenant: str, *, limit: int) -> list[dict]:
    """RLS 会话里取本租户全部差评轮次，新的在前。"""
    async with session_scope(tenant) as session:
        rows = (await session.execute(
            select(Turn.id, Turn.question, Turn.route, Turn.degraded, Turn.citations, Turn.feedback, Turn.created_at)
            .where(Turn.feedback["rating"].astext == "down")
            .order_by(Turn.created_at.desc()).limit(limit))).all()
        return [to_item(**dict(r._mapping)) for r in rows]


def dump_candidates(path: Path, *, tenant: str, kb: str, items: list[dict]) -> int:
    """写 spec 格式；返回 doc 为空（待补）的条数。"""
    empty = sum(1 for it in items if not it["doc"])
    text = yaml.safe_dump({"tenant": tenant, "kb": kb, "items": items}, allow_unicode=True, sort_keys=False, width=200)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + text, encoding="utf-8")
    return empty


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="导出差评轮次为 golden_spec 候选（不自动入库）")
    ap.add_argument("--tenant", required=True)
    ap.add_argument("--kb", required=True, help="候选里写的库名；人工核对后可改")
    ap.add_argument("--out", default=str(BACKEND_ROOT / "eval" / "golden_spec_candidates.yaml"))
    ap.add_argument("--limit", type=int, default=500)
    a = ap.parse_args(argv)
    async def _run() -> list[dict]:
        try:
            return await collect(a.tenant, limit=a.limit)
        finally:
            await dispose_engine()   # 与建连同一个循环里销毁：asyncpg 连接绑定创建它的循环

    init_engine()
    items = asyncio.run(_run())
    empty = dump_candidates(Path(a.out), tenant=a.tenant, kb=a.kb, items=items)
    print(f"down-turns={len(items)} doc_empty={empty} -> {a.out}  （补齐 doc 后才能过 build_golden）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
