"""golden_sql.jsonl 的格式、校验与读写（MB-5 的数据层）。

一行一条：{"id", "question", "tables", "expected_sql", "table_name", "tags", "note"}。
- tables 是这道题用到的业务表 [{"name", "columns", "schema", "dsn_alias"}]——评测不碰 PG，护栏用的 allowed 直接由它构造。
- expected_sql 是人写的标准答案（PostgreSQL 方言）。不要写 *：护栏会把 * 展开成显式列，展开结果与手写的无法逐字比对；
  LIMIT 写不写都行——比对的是过护栏之后的两边（护栏会补上 LIMIT max_rows）。
- table_name 对应工具参数（hint），给 pick_tables 收窄；null 表示不提示。
- tags 分层看（simple / count / filter / aggregate / time / join / having / limit / hint / no-limit）。
加载即校验（评测集错了比不评更糟）：坏行带行号抛 GoldenSqlError——不是 JSON、未知字段、id 重复、空表、列重复、
expected_sql 解析不了 / 含 * / 过不了护栏 / 引用了 tables 之外的表 / table_name 不在 tables 里。
执行与指标在 app.core.eval.runner_sql；CLI 在 app.core.eval.score_sql。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot.optimizer.qualify import qualify as _qualify
from sqlglot import exp

from app.core.rag.tables.query import RegistryRow
from app.core.rag.tables.sql_guard import AllowedTable, SqlRejected, guard

READ = "postgres"          # 业务库方言，与 sql_guard.SAFE_PG 一致
LOAD_MAX_ROWS = 200         # 加载自检用固定值：评测集的健康不该随 profile 变
LOAD_TIMEOUT_MS = 5000


class GoldenSqlError(ValueError):
    """评测集本身有问题（格式 / 缺字段 / 重复 id / 标准答案不合法）。"""


@dataclass(frozen=True, slots=True)
class GoldenSqlTable:
    name: str
    columns: tuple[str, ...]
    schema: str = "public"
    dsn_alias: str = ""

    def allowed(self) -> AllowedTable:
        return AllowedTable(self.name, tuple(c.partition(" # ")[0].strip() for c in self.columns), self.schema, self.dsn_alias) # 白名单只认 # 前的列名，与 rows 同口径


@dataclass(frozen=True, slots=True)
class GoldenSqlItem:
    id: str
    question: str
    tables: tuple[GoldenSqlTable, ...]
    expected_sql: str
    table_name: str | None = None
    tags: tuple[str, ...] = ()
    note: str = ""

    @property
    def rows(self) -> list[RegistryRow]:
        """喂给 render_prompt / pick_tables 的登记行（评测集自带，不查库）。"""
        return [RegistryRow(t.name, t.dsn_alias, [{"name": c.partition(" # ")[0].strip(), "type": "", "comment": c.partition(" # ")[2].strip()} for c in t.columns])
                    for t in self.tables]  # 形状 = RegistryRow docstring 的 [{name, type, comment}]：to_allowed/render_prompt/pick_tables 都按字典读

    @property
    def allowed(self) -> dict[str, AllowedTable]:
        """喂给 guard 的白名单。"""
        return {t.name: t.allowed() for t in self.tables}


_FALLBACKS: list[str] = []  # canonical 最近一次回退的异常摘要——评测不能因归一化中断，但必须留痕


def _plain(t: exp.Expression) -> str:
    for tbl in t.find_all(exp.Table): tbl.set("alias", None)
    return t.sql(dialect=READ, normalize=True, comments=False)


def _map_aliases(t: exp.Expression) -> None:
    """不需要 schema 的确定性归一：别名.列 → 表名.列（别名来自 FROM/JOIN）；单表查询的未限定列补上该表名；多表未限定列不猜归属。"""
    tables = list(t.find_all(exp.Table))
    amap = {tbl.alias.lower(): tbl.name for tbl in tables if tbl.alias}
    for col in t.find_all(exp.Column):
        if col.table and col.table.lower() in amap: col.set("table", amap[col.table.lower()])
        elif not col.table and len(tables) == 1: col.set("table", tables[0].name)


def canonical(sql: str, allowed: dict | None = None) -> str:
    """评测用归一化。allowed（表 → 列的白名单）非空时，把它当 schema 抹平“同义不同形”——
    表别名、列是否限定、ORDER BY/GROUP BY 里的输出别名与未限定列、ASC、大小写与引号；
    只做形式归一，不改语义：列集合、JOIN 顺序、LIMIT、WHERE 条件不同就是不同。
    allowed 为空时不进 qualify：只做别名映射、单表未限定列补全等表面归一。
    归一化异常时退回纯归一并记入 _FALLBACKS，不抛。"""
    t = sqlglot.parse_one(sql, read=READ)
    if not allowed:
        _map_aliases(t)
        return _plain(t)
    try:
        schema = {name: {c.lower(): "text" for c in tab.columns} for name, tab in allowed.items()}
        t = _qualify(t, dialect=READ, schema=schema, expand_alias_refs=True, validate_qualify_columns=False, quote_identifiers=False)
        _map_aliases(t)  # qualify 把别名列限定到别名上，这里换回表名
        owners: dict[str, list[str]] = {}
        for tn, cols in schema.items():
            for c in cols: owners.setdefault(c, []).append(tn)
        for col in t.find_all(exp.Column):
            if not col.table and len(owners.get(col.name.lower(), [])) == 1: col.set("table", owners[col.name.lower()][0])  # 残余未限定列：schema 里唯一归属才补
        for o in t.find_all(exp.Ordered):
            if o.args.get("desc") is False: o.set("desc", None)
        return _plain(t)
    except Exception as exc:  # noqa: BLE001  评测不能因为归一化失败而中断，但要留痕
        _FALLBACKS.append(("%s: %s" % (type(exc).__name__, exc))[:160])
        return _plain(sqlglot.parse_one(sql, read=READ))
def _str_list(raw: dict, key: str, where: str) -> tuple[str, ...]:
    val = raw.get(key, [])
    if val is None:
        val = []
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise GoldenSqlError(f"{where}: {key} 必须是非空字符串组成的数组")
    if len(set(val)) != len(val):
        raise GoldenSqlError(f"{where}: {key} 有重复项: {val!r}")
    if key == "columns":  # 允许 "列名 # 注释"，但按 # 前的列名查重
        names = [v.partition(" # ")[0].strip() for v in val]
        if any(not n for n in names) or len(set(names)) != len(names):
            raise GoldenSqlError(f"{where}: 列名（# 前的部分）为空或重复: {names!r}")
    return tuple(val)


def _parse_table(raw: Any, where: str) -> GoldenSqlTable:
    if not isinstance(raw, dict):
        raise GoldenSqlError(f"{where}: tables 每项必须是 JSON 对象")
    unknown = set(raw) - {f.name for f in fields(GoldenSqlTable)}
    if unknown:
        raise GoldenSqlError(f"{where}: tables 项有未知字段 {sorted(unknown)}")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise GoldenSqlError(f"{where}: tables.name 不能为空")
    if "columns" not in raw:
        raise GoldenSqlError(f"{where}: tables 项缺 columns")
    schema, alias = raw.get("schema", "public"), raw.get("dsn_alias", "")
    for k, v in (("schema", schema), ("dsn_alias", alias)):
        if not isinstance(v, str):
            raise GoldenSqlError(f"{where}: tables.{k} 必须是字符串")
    return GoldenSqlTable(name, _str_list(raw, "columns", where), schema, alias)


def _check_expected(sql: str, allowed: dict[str, AllowedTable], where: str) -> None:
    try:
        tree = sqlglot.parse_one(sql, read=READ)
    except sqlglot.errors.SqlglotError as e:
        raise GoldenSqlError(f"{where}: expected_sql 解析不了: {e}") from e
    for node in tree.walk():
        star = (isinstance(node, exp.Star) and not isinstance(node.parent, exp.Func)) or (
            isinstance(node, exp.Column) and isinstance(node.this, exp.Star))
        if star:
            raise GoldenSqlError(f"{where}: expected_sql 不要写 *（护栏会展开，无法逐字比对）")
    try:
        guard(sql, allowed, max_rows=LOAD_MAX_ROWS, statement_timeout_ms=LOAD_TIMEOUT_MS)
    except SqlRejected as e:
        raise GoldenSqlError(f"{where}: expected_sql 过不了护栏: {e}") from e


def parse_line(line_no: int, line: str) -> GoldenSqlItem:
    where = f"第 {line_no} 行"
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as e:
        raise GoldenSqlError(f"{where}: 不是合法 JSON（{e.msg}）") from e
    if not isinstance(raw, dict):
        raise GoldenSqlError(f"{where}: 必须是 JSON 对象")
    unknown = set(raw) - {f.name for f in fields(GoldenSqlItem)}
    if unknown:
        raise GoldenSqlError(f"{where}: 未知字段 {sorted(unknown)}")
    item_id, question = raw.get("id"), raw.get("question")
    if not isinstance(item_id, str) or not item_id.strip():
        raise GoldenSqlError(f"{where}: id 不能为空")
    if not isinstance(question, str) or not question.strip():
        raise GoldenSqlError(f"{where}: question 不能为空")
    raw_tables = raw.get("tables")
    if not isinstance(raw_tables, list) or not raw_tables:
        raise GoldenSqlError(f"{where}: tables 不能为空")
    tables = tuple(_parse_table(t, where) for t in raw_tables)
    names = [t.name for t in tables]
    if len(set(names)) != len(names):
        raise GoldenSqlError(f"{where}: tables 有重复表名: {names!r}")
    expected = raw.get("expected_sql")
    if not isinstance(expected, str) or not expected.strip():
        raise GoldenSqlError(f"{where}: expected_sql 不能为空")
    hint = raw.get("table_name")
    if hint is not None and (not isinstance(hint, str) or hint not in names):
        raise GoldenSqlError(f"{where}: table_name 必须是 null 或 tables 里的表名之一: {hint!r}")
    tags = _str_list(raw, "tags", where)
    note = raw.get("note", "")
    if not isinstance(note, str):
        raise GoldenSqlError(f"{where}: note 必须是字符串")
    item = GoldenSqlItem(item_id, question.strip(), tables, expected.strip(), hint, tags, note)
    _check_expected(item.expected_sql, item.allowed, where)
    return item


def load_golden_sql(path: str | Path) -> list[GoldenSqlItem]:
    items: list[GoldenSqlItem] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            item = parse_line(line_no, line)
            if item.id in seen:
                raise GoldenSqlError(f"第 {line_no} 行: id 重复 {item.id!r}")
            seen.add(item.id)
            items.append(item)
    if not items:
        raise GoldenSqlError(f"评测集为空: {path}")
    return items


def dump_golden_sql(items: list[GoldenSqlItem], path: str | Path) -> int:
    """写回 jsonl（tuple / 嵌套 dataclass 自动变 list / dict）。返回条数。"""
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    return len(items)
