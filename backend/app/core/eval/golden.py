"""golden_set.jsonl 的格式、校验与读写（10-1 的数据层）。

一行一条：{"id", "query", "kb_ids", "relevant_chunk_ids", "relevant_doc_ids", "route", "tags", "note"}。
- 相关项按 chunk id 标（检索命中的去重键就是 chunk id）；relevant_doc_ids 是「同文档即算对」的宽松口径；
  两者至少填一个，可以都填。
- route 是期望路由（TurnRoute 的值），给 classify_route 校准用；null 表示这条不参与路由判分。
- tags 用来分层看召回（keyword=编号/专名类，专测 FTS 路；semantic；paraphrase），不限定取值。
- kb_ids 必须属于同一个租户：生产装配 build_retriever(tenant_id) 的 FTS 路走 RLS 会话，别的租户的 kb 会被静默过滤成空。
加载即校验：坏行带行号抛 GoldenSetError——评测集错了比不评更糟。
指标在 app.core.eval.metrics；执行在 app.core.eval.runner；装配在 app.core.rag.assembly.build_retriever(tenant_id)。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROUTES = frozenset({"rag", "chitchat", "structured", "agent", "clarify"})  # TurnRoute 的值（app/core/db/models.py）


class GoldenSetError(ValueError):
    """评测集本身有问题（格式/缺字段/重复 id）。"""


@dataclass(frozen=True, slots=True)
class GoldenItem:
    id: str
    query: str
    kb_ids: tuple[str, ...]
    relevant_chunk_ids: tuple[str, ...]
    relevant_doc_ids: tuple[str, ...] = ()
    route: str | None = None
    tags: tuple[str, ...] = ()
    note: str = ""


def _str_list(raw: dict, key: str, where: str) -> tuple[str, ...]:
    val = raw.get(key, [])
    if val is None:
        val = []
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise GoldenSetError(f"{where}: {key} 必须是非空字符串组成的数组")
    if len(set(val)) != len(val):
        raise GoldenSetError(f"{where}: {key} 有重复项: {val!r}")
    return tuple(val)


def parse_line(line_no: int, line: str) -> GoldenItem:
    where = f"第 {line_no} 行"
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as e:
        raise GoldenSetError(f"{where}: 不是合法 JSON（{e.msg}）") from e
    if not isinstance(raw, dict):
        raise GoldenSetError(f"{where}: 必须是 JSON 对象")
    unknown = set(raw) - {f.name for f in fields(GoldenItem)}
    if unknown:
        raise GoldenSetError(f"{where}: 未知字段 {sorted(unknown)}")
    item_id, query = raw.get("id"), raw.get("query")
    if not isinstance(item_id, str) or not item_id.strip():
        raise GoldenSetError(f"{where}: id 不能为空")
    if not isinstance(query, str) or not query.strip():
        raise GoldenSetError(f"{where}: query 不能为空")
    kb_ids = _str_list(raw, "kb_ids", where)
    if not kb_ids:
        raise GoldenSetError(f"{where}: kb_ids 不能为空：检索禁止无租户过滤")
    chunks = _str_list(raw, "relevant_chunk_ids", where)
    docs = _str_list(raw, "relevant_doc_ids", where)
    if not chunks and not docs:
        raise GoldenSetError(f"{where}: relevant_chunk_ids 与 relevant_doc_ids 至少填一个")
    route = raw.get("route")
    if route is not None and (not isinstance(route, str) or route not in ROUTES):
        raise GoldenSetError(f"{where}: route 必须是 null 或 {sorted(ROUTES)} 之一: {route!r}")
    tags = _str_list(raw, "tags", where)
    note = raw.get("note", "")
    if not isinstance(note, str):
        raise GoldenSetError(f"{where}: note 必须是字符串")
    return GoldenItem(item_id, query.strip(), kb_ids, chunks, docs, route, tags, note)


def load_golden(path: str | Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            item = parse_line(line_no, line)
            if item.id in seen:
                raise GoldenSetError(f"第 {line_no} 行: id 重复 {item.id!r}")
            seen.add(item.id)
            items.append(item)
    if not items:
        raise GoldenSetError(f"评测集为空: {path}")
    return items


def dump_golden(items: list[GoldenItem], path: str | Path) -> int:
    """写回 jsonl（tuple 自动变 list）。返回条数。"""
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    return len(items)
