"""评测集标注与构建（10-1 ⑥）。

golden_spec.yaml 是标注的唯一事实源：kb / doc / anchor 都是稳定引用（知识库名、文件名、原文片段），重灌不变。
golden_set.jsonl 里的 chunk id / doc id 是入库时生成的，只对「这一次入库的库」有效——不提交，重灌后重新 build。
anchor 必须恰好落在所属文档的一个 child 块里（子串即算）；命中 0 块或 ≥2 块都拒绝：相关块不能有歧义。

python -m app.core.eval.build_golden --spec eval/golden_spec.yaml --out eval/golden_set.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import dispose_engine, init_engine, session_scope
from app.core.db.models import Chunk, DocStatus, Document, KnowledgeBase
from app.core.eval.golden import ROUTES, GoldenItem, GoldenSetError, _str_list, dump_golden

BACKEND_ROOT = Path(__file__).resolve().parents[3]
TOP_FIELDS = frozenset({"tenant", "kb", "items"})
ITEM_FIELDS = frozenset({"id", "query", "doc", "anchors", "tags", "route", "note"})
ANCHOR_MAX = 200  # 锚点是一句原文；太长等于复制块，说明标注没抓到要点


class SpecError(ValueError):
    """标注文件本身有问题（格式 / 缺字段 / 锚点歧义 / 文档没入库）。"""


@dataclass(frozen=True, slots=True)
class SpecItem:
    id: str
    query: str
    doc: str
    anchors: tuple[str, ...]  # 空 = 只按文档判（relevant_doc_ids），不评 chunk 级召回
    tags: tuple[str, ...]
    route: str | None
    note: str


def _text(raw: dict, key: str, where: str) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or not val.strip():
        raise SpecError(f"{where}: {key} 不能为空")
    return val.strip()


def _strs(raw: dict, key: str, where: str) -> tuple[str, ...]:
    """复用 golden 的列表校验，但把 GoldenSetError 换成 SpecError：标注文件的问题只报一种异常。"""
    try:
        return _str_list(raw, key, where)
    except GoldenSetError as e:
        raise SpecError(str(e)) from e


def parse_spec(data: object) -> tuple[str, str, list[SpecItem]]:
    """spec 的字典形态 → (tenant, kb 名, 条目)。加载即校验：标注错了比不评更糟。"""
    if not isinstance(data, dict):
        raise SpecError("顶层必须是映射")
    unknown = set(data) - TOP_FIELDS
    if unknown:
        raise SpecError(f"顶层未知字段 {sorted(unknown)}")
    tenant, kb = _text(data, "tenant", "顶层"), _text(data, "kb", "顶层")
    raw_items = data.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise SpecError("items 必须是非空数组")
    items: list[SpecItem] = []
    seen: set[str] = set()
    for n, raw in enumerate(raw_items, 1):
        where = f"第 {n} 条"
        if not isinstance(raw, dict):
            raise SpecError(f"{where}: 必须是映射")
        unknown = set(raw) - ITEM_FIELDS
        if unknown:
            raise SpecError(f"{where}: 未知字段 {sorted(unknown)}")
        item_id = _text(raw, "id", where)
        if item_id in seen:
            raise SpecError(f"{where}: id 重复 {item_id!r}")
        seen.add(item_id)
        anchors = _strs(raw, "anchors", where)  # 和 golden 同一校验：非空字符串、无重复
        if any(len(a) > ANCHOR_MAX for a in anchors):
            raise SpecError(f"{where}: anchors 每条不超过 {ANCHOR_MAX} 字")
        route = raw.get("route")
        if route is not None and (not isinstance(route, str) or route not in ROUTES):
            raise SpecError(f"{where}: route 必须是 null 或 {sorted(ROUTES)} 之一: {route!r}")
        note = raw.get("note", "")
        if not isinstance(note, str):
            raise SpecError(f"{where}: note 必须是字符串")
        items.append(SpecItem(item_id, _text(raw, "query", where), _text(raw, "doc", where), anchors,
                             _strs(raw, "tags", where), route, note))
    return tenant, kb, items


def load_spec(path: str | Path) -> tuple[str, str, list[SpecItem]]:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise SpecError(f"不是合法 YAML: {e}") from e
    return parse_spec(data)


async def _doc(session: AsyncSession, cache: dict[str, Document], kb_id: str, filename: str) -> Document:
    """按 kb_id + 文件名查。RLS 只到租户级，同租户两个库可以有同名文件，少了 kb_id 会拿错库。"""
    if filename not in cache:
        doc = (await session.execute(select(Document).where(Document.kb_id == kb_id, Document.filename == filename))).scalars().first()
        if doc is None:
            raise SpecError(f"文档不存在: {filename!r}（目标库内按文件名查不到）")
        if doc.status in (DocStatus.uploading, DocStatus.parsing, DocStatus.indexing, DocStatus.failed):
            raise SpecError(f"文档 {filename!r} 状态是 {doc.status.value}，入库没完成，先别标")
        cache[filename] = doc
    return cache[filename]


async def resolve_items(session: AsyncSession, kb_name: str, items: Sequence[SpecItem]) -> list[GoldenItem]:
    """在调用方的 RLS 会话里把标注解析成 GoldenItem：kb / 文档按名字查，锚点按子串查本文档的 child 块。"""
    kb_id = (await session.execute(select(KnowledgeBase.id).where(KnowledgeBase.name == kb_name))).scalars().first()
    if kb_id is None:
        raise SpecError(f"知识库不存在: {kb_name!r}（本租户下按名字查不到）")
    docs: dict[str, Document] = {}
    out: list[GoldenItem] = []
    for it in items:
        doc = await _doc(session, docs, kb_id, it.doc)
        chunk_ids: list[str] = []
        for anchor in it.anchors:
            hits = (await session.execute(
                select(Chunk.id).where(Chunk.doc_id == doc.id, Chunk.kind == "child",
                                       Chunk.content.contains(anchor, autoescape=True)))).scalars().all()
            if len(hits) != 1:
                raise SpecError(f"{it.id}: 锚点 {anchor!r} 在 {it.doc} 里命中 {len(hits)} 块，必须恰好 1 块")
            chunk_ids.append(str(hits[0]))
        out.append(GoldenItem(it.id, it.query, (str(kb_id),), tuple(chunk_ids), (str(doc.id),),
                             it.route, it.tags, it.note))
    return out


def build(spec_path: str | Path, out_path: str | Path) -> dict:
    """读标注 → 解析 → 写 jsonl。CLI 不经 lifespan：引擎自己建、在同一个循环里销毁。"""
    tenant, kb_name, items = load_spec(spec_path)
    init_engine()

    async def go() -> list[GoldenItem]:
        try:
            async with session_scope(tenant) as session:
                return await resolve_items(session, kb_name, items)
        finally:
            await dispose_engine()

    resolved = asyncio.run(go())
    n = dump_golden(resolved, out_path)
    return {"n": n, "with_chunks": sum(1 for r in resolved if r.relevant_chunk_ids),
            "tags": dict(Counter(t for r in resolved for t in r.tags))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.core.eval.build_golden",
                                description="按 golden_spec.yaml 解析出 golden_set.jsonl（重灌语料后必须重跑）")
    p.add_argument("--spec", type=Path, default=BACKEND_ROOT / "eval" / "golden_spec.yaml")
    p.add_argument("--out", type=Path, default=BACKEND_ROOT / "eval" / "golden_set.jsonl")
    a = p.parse_args(argv)
    try:
        s = build(a.spec, a.out)
    except SpecError as e:
        print(f"标注错误：{e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"读写失败：{e}", file=sys.stderr)
        return 2
    print(f"golden_set: {s['n']} 条（{s['with_chunks']} 条带 chunk 标注）→ {a.out}  tags={s['tags']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())