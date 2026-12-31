"""golden_sql 的执行层（MB-5）：给一个「出 SQL」的函数和一组 GoldenSqlItem，逐条走生产同一条链并算指标。

链与 run_table_query 相同：pick_tables(question, rows, hint) → to_allowed(chosen) → generate(question, chosen) → guard → 比对。
generate 是测试缝：(question, rows) -> (sql_text, prompt_version)；生产由 score_sql 注入 query.generate_sql + 真模型。
三分类（红线 18）：
- error           系统故障——generate / pick_tables 抛异常。该条指标全 None，不进任何分母。
- guard_ok=False  模型生成错——护栏拒绝，或 pick_tables 没选中表。进 exact 的分母（拒绝就是错）。
- 其余            过了护栏，exact = canonical(guard(生成)) == canonical(guard(expected))。
两边都先过护栏再比对：护栏会展开 *、补 LIMIT，原文不可比。逐条串行：评测要可复现。"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from app.core.eval.golden_sql import GoldenSqlItem, canonical
from app.core.rag.tables.query import pick_tables, to_allowed
from app.core.rag.tables.sql_guard import SqlRejected, guard

GenerateFn = Callable[[str, list], Awaitable[tuple[str, str]]]
NO_TABLE = "pick_tables 未选中任何表"


@dataclass(frozen=True, slots=True)
class ItemSqlResult:
    id: str
    question: str
    tags: tuple[str, ...]
    expected_sql: str
    actual_sql: str | None       # 过护栏后的 SQL；护栏拒绝 / 系统故障时为 None
    guard_ok: bool | None       # None = 系统故障，没走到护栏
    guard_reason: str | None    # 护栏的拒绝原因 / NO_TABLE
    exact: bool | None
    error: str | None           # None = 这条拿到了生成结果；否则 "<异常类型>: <消息>"
    prompt_version: str | None = None
    rejected_sql: str | None = None # 护栏拒绝时保留的原文前 200 字符；其余为 None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True, slots=True)
class EvalSqlReport:
    items: tuple[ItemSqlResult, ...]
    meta: Mapping[str, Any]      # 配置快照（max_rows / statement_timeout_ms / llm_role / n_items …）

    def tags(self) -> list[str]:
        return sorted({t for r in self.items for t in r.tags})

    def summary(self, tag: str | None = None) -> dict[str, int | float | None]:
        """整体或按标签分层。guard_pass / exact 只对拿到生成结果的条目平均（拒绝算错，进分母）。"""
        sel = [r for r in self.items if tag is None or tag in r.tags]
        ok = [r for r in sel if r.ok]
        return {"n": len(sel), "failed": len(sel) - len(ok),
                "rejected": sum(1 for r in ok if not r.guard_ok),
                "guard_pass": _rate([r.guard_ok for r in ok]),
                "exact": _rate([r.exact for r in ok])}

    def to_json(self, indent: int | None = 2) -> str:
        body = {"meta": dict(self.meta), "summary": self.summary(),
                "by_tag": {t: self.summary(t) for t in self.tags()},
                "items": [asdict(r) for r in self.items]}
        return json.dumps(body, ensure_ascii=False, indent=indent)


def _rate(vals: Sequence[bool | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None]
    return sum(xs) / len(xs) if xs else None


async def run_golden_sql(
    generate: GenerateFn, items: Sequence[GoldenSqlItem], *, max_rows: int, statement_timeout_ms: int,
    meta: Mapping[str, Any] | None = None,
) -> EvalSqlReport:
    """逐条走链。评测集为空是调用方 bug，直接抛。"""
    if not items:
        raise ValueError("评测集为空")
    kw = {"max_rows": max_rows, "statement_timeout_ms": statement_timeout_ms}
    results: list[ItemSqlResult] = []
    for item in items:
        head = (item.id, item.question, item.tags, item.expected_sql)
        try:
            chosen = pick_tables(item.question, item.rows, item.table_name)
        except Exception as e:  # noqa: BLE001 —— 评测层把一切异常记成该条系统故障，不让一条坏数据中断整次评测
            results.append(ItemSqlResult(*head, None, None, None, None, f"{type(e).__name__}: {e}"))
            continue
        if not chosen:
            results.append(ItemSqlResult(*head, None, False, NO_TABLE, False, None))
            continue
        allowed = to_allowed(chosen)
        version: str | None = None
        try:
            sql_text, version = await generate(item.question, chosen)
        except Exception as e:  # noqa: BLE001
            results.append(ItemSqlResult(*head, None, None, None, None, f"{type(e).__name__}: {e}", version))
            continue
        try:
            actual = guard(sql_text, allowed, **kw)
        except SqlRejected as e:
            results.append(ItemSqlResult(*head, None, False, str(e), False, None, version, (sql_text or "")[:200]))
            continue
        reference = guard(item.expected_sql, item.allowed, **kw)  # 加载时已验证过，不会拒
        exact = canonical(actual.sql, item.allowed) == canonical(reference.sql, item.allowed)  # D47：用白名单当 schema 归一
        results.append(ItemSqlResult(*head, actual.sql, True, None, exact, None, version))
    m = dict(meta or {})
    m.setdefault("max_rows", max_rows)
    m["statement_timeout_ms"] = statement_timeout_ms
    m["n_items"] = len(items)
    return EvalSqlReport(tuple(results), m)
