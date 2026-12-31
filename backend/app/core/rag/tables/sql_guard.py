"""Text2SQL 护栏（1-8，红线 2）：模型生成的 SQL 在执行前必须过三道关。
① 单条只读 SELECT：sqlglot AST 校验（不靠正则）——恰一条语句、根为 SELECT、无 INTO / FOR UPDATE、函数不在黑名单；
   注释在重生成时丢弃，模型藏在注释里的东西到不了数据库。
② 表与列 ⊂ 白名单：白名单由调用方按租户从 schema_registry 取（enabled 且部门权限通过），本模块不连库、不认识租户；
   CTE 别名不算表；跨库引用拒绝；命中的表必须同一个 dsn_alias（跨业务库 JOIN 物理上不存在）；
   限定列属于该表/别名的登记列，非限定列属于任一命中表的并集；SELECT * 展开为登记列（count(*) 保留）。
③ 强制 LIMIT ≤ max_rows：无 LIMIT / 非字面量 / 超额 → 置为 max_rows；OFFSET 不动。statement_timeout_ms 原样回传，执行器 SET LOCAL。
拒绝原因 SqlRejected.reason 可原样交回模型：这里从不接触连接串。"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType

FORBIDDEN_FUNCTIONS = frozenset({
    "pg_sleep", "pg_read_file", "pg_ls_dir", "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf",
    "pg_export_snapshot", "pg_backend_pid", "set_config", "lo_import", "lo_export", "query_to_xml",
    "current_setting", "current_user", "session_user", "inet_server_addr", "inet_server_port", "version",
})
SAFE_PG = frozenset({"pg_typeof", "pg_size_pretty"})
SYSTEM_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast"})


class SqlRejected(ValueError):
    """护栏拒绝。reason 是给模型看的文本，不含连接信息。"""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class AllowedTable:
    name: str                                 # 小写、不含 schema
    columns: frozenset[str]                   # 小写
    schema: str | None = None                # 登记时的 schema（小写）；None = 未带 schema
    dsn_alias: str = ""                       # 同一次查询里所有表的 dsn_alias 必须相同

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", self.name.lower())
        object.__setattr__(self, "columns", frozenset(c.lower() for c in self.columns))
        if self.schema:
            object.__setattr__(self, "schema", self.schema.lower())


@dataclass(frozen=True)
class GuardedSQL:
    sql: str
    tables: tuple[str, ...]                   # 命中的登记表名（去重排序）
    columns: tuple[str, ...]                 # 查询里用到的登记列（去重排序），执行器据此带单位
    limit: int
    statement_timeout_ms: int


def allowed_from_registry(rows: Iterable[tuple[str, str, Iterable[str]]]) -> dict[str, AllowedTable]:
    """schema_registry 行 → 白名单。rows: (table_name, dsn_alias, columns)。table_name 可带 schema（schema.table）。
    调用方负责过滤 enabled / 部门权限 / 租户——这里只做形状整理。"""
    out: dict[str, AllowedTable] = {}
    for table_name, dsn_alias, columns in rows:
        schema, _, name = table_name.lower().partition(".")
        if not _:                        # partition 没找到 '.'：name 在第一个位置
            name, schema = schema, None
        out[name] = AllowedTable(name, frozenset(columns), schema=schema, dsn_alias=dsn_alias)
    return out


def _lower_or_empty(node, key: str) -> str:
    return (node.text(key) or "").lower()


def _is_forbidden(name: str) -> bool:
    return name in FORBIDDEN_FUNCTIONS or name.startswith("dblink") or (name.startswith("pg_") and name not in SAFE_PG)


def _check_function_tokens(text: str) -> None:
    """函数名以 token 流为准：标识符后紧跟 ( 就是函数调用，与 sqlglot 把它建成什么节点无关。
    MB5-1/1b 两轮实测：匿名函数（pg_sleep 等）的 AST 形状与预期不符，按节点取名不可靠（红线 2 的只读边界不能押在第三方 AST 上）。
    在 parse 之前对原文做，带引号的 "pg_sleep"(...) 也拦。"""
    try:
        tokens = sqlglot.tokenize(text, read="postgres")
    except sqlglot.errors.TokenizerError:
        raise SqlRejected("SQL 无法解析：只接受单条 SELECT") from None
    for tok, nxt in zip(tokens, tokens[1:]):
        if nxt.token_type != TokenType.L_PAREN or not tok.text:
            continue
        name = tok.text.strip('"`[]').lower()
        if name and (name[0].isalpha() or name[0] == "_") and _is_forbidden(name):
            raise SqlRejected(f"不允许使用函数 {name}")


def _check_functions(stmt: exp.Expression) -> None:
    """AST 一侧兜底：已知函数按 sql_name()，其余按 .name / this.name；两处都查，和 token 流互为冗余。"""
    for f in stmt.find_all(exp.Func):
        names = {f.sql_name().lower(), f.name.lower()}
        if isinstance(f.this, exp.Expression):
            names.add(f.this.name.lower())
        bad = sorted(n for n in names if n and _is_forbidden(n))
        if bad:
            raise SqlRejected(f"不允许使用函数 {bad[0]}")


def _resolve_tables(stmt: exp.Expression, allowed: Mapping[str, AllowedTable]) -> tuple[list[AllowedTable], dict[str, AllowedTable]]:
    """返回 (命中的登记表, 别名/表名 → 登记表 的作用域)。"""
    cte_aliases = {cte.alias.lower() for cte in stmt.find_all(exp.CTE)}
    resolved: list[AllowedTable] = []
    scope: dict[str, AllowedTable] = {}
    for t in stmt.find_all(exp.Table):
        name = t.name.lower()
        if not name or isinstance(t.this, exp.Expression) and not isinstance(t.this, exp.Identifier):
            raise SqlRejected("FROM 子句只能是登记的表")
        if name in cte_aliases:
            continue
        if _lower_or_empty(t, "catalog"):
            raise SqlRejected("不允许跨库引用")
        schema = _lower_or_empty(t, "db")
        if schema in SYSTEM_SCHEMAS or name.startswith("pg_"):
            raise SqlRejected("不允许访问系统目录")
        entry = allowed.get(name)
        if entry is None:
            raise SqlRejected(f"表 {name} 未登记或无权访问")
        if schema and entry.schema and schema != entry.schema:
            raise SqlRejected(f"表 {schema}.{name} 不在登记的 schema 下")
        if entry not in resolved:
            resolved.append(entry)
        scope[(t.alias or name).lower()] = entry
    if len({e.dsn_alias for e in resolved}) > 1:
        raise SqlRejected("不允许跨业务库 JOIN：命中的表属于不同的业务库")
    return resolved, scope


def _is_star(e: exp.Expression) -> bool:
    """SELECT * 是 exp.Star；SELECT t.* 在 sqlglot 里是 Column(this=Star, table=t)，不是 Star(this=t)。"""
    return isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))


def _expand_stars(stmt: exp.Select, resolved: list[AllowedTable], scope: dict[str, AllowedTable]) -> None:
    """SELECT * / t.* → 登记列的显式列表；count(*) 保留；其它位置的 * 拒绝。"""
    if not any(_is_star(e) for e in stmt.expressions):
        return
    qualifier: dict[AllowedTable, str] = {}
    for alias, entry in scope.items():
        qualifier.setdefault(entry, alias)
    out = []
    for e in stmt.expressions:
        if not _is_star(e):
            out.append(e)
            continue
        owner = e.text("table").lower()
        targets = [scope[owner]] if owner else resolved
        if owner and targets[0] is None:
            raise SqlRejected(f"* 所属的表或别名 {owner} 未知")
        if not targets:
            raise SqlRejected("没有可展开的表")
        for tbl in targets:
            if not tbl.columns:
                raise SqlRejected(f"表 {tbl.name} 没有登记列，不能用 *")
            out.extend(exp.column(c, table=qualifier.get(tbl) or tbl.name) for c in sorted(tbl.columns))
    stmt.set("expressions", out)
    for s in stmt.find_all(exp.Star):            # 展开后还留在 SELECT 列表之外的 *（WHERE / GROUP BY 等）
        if not isinstance(s.parent, exp.Func):
            raise SqlRejected("不允许在此处使用 *")


def _check_columns(stmt: exp.Expression, resolved: list[AllowedTable], scope: dict[str, AllowedTable]) -> None:
    cte_aliases = {cte.alias.lower() for cte in stmt.find_all(exp.CTE)}
    select_aliases = {e.alias.lower() for e in stmt.expressions if isinstance(e, exp.Alias)}
    for c in stmt.find_all(exp.Column):
        if _is_star(c):
            continue
        owner = c.text("table").lower()
        col = c.name.lower()
        if owner in cte_aliases or (not owner and col in select_aliases):
            continue
        if owner:
            tbl = scope.get(owner)
            if tbl is None:
                raise SqlRejected(f"列 {owner}.{col} 引用了未知的表或别名")
            if col not in tbl.columns:
                raise SqlRejected(f"列 {col} 不在表 {tbl.name} 的登记列里")
        elif not any(col in e.columns for e in resolved):
            raise SqlRejected(f"列 {col} 未登记")


def _enforce_limit(stmt: exp.Select, max_rows: int) -> int:
    node = stmt.args.get("limit")
    existing: int | None = None
    if isinstance(node, exp.Limit):
        try:
            existing = int(node.expression.to_py())
        except (AttributeError, TypeError, ValueError):
            existing = None
    if existing is not None and existing <= max_rows:
        return existing
    if isinstance(node, exp.Limit):
        node.set("expression", exp.Literal.number(max_rows))
    else:
        stmt.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
    return max_rows


def guard(sql: str, allowed: Mapping[str, AllowedTable], *, max_rows: int, statement_timeout_ms: int) -> GuardedSQL:
    """三道护栏。通过则返回可执行 SQL；否则抛 SqlRejected（reason 可交回模型）。"""
    text = (sql or "").strip()
    if not text:
        raise SqlRejected("SQL 为空")
    _check_function_tokens(text)
    try:
        statements = [s for s in sqlglot.parse(text, read="postgres") if s is not None]
    except sqlglot.errors.ParseError:
        raise SqlRejected("SQL 无法解析：只接受单条 SELECT") from None
    if len(statements) != 1:
        raise SqlRejected(f"只接受单条语句，收到 {len(statements)} 条")
    stmt = statements[0]
    if not isinstance(stmt, exp.Select):
        raise SqlRejected("只接受 SELECT 查询")
    if stmt.args.get("into"):
        raise SqlRejected("不允许 SELECT INTO")
    if stmt.args.get("locks"):
        raise SqlRejected("不允许 FOR UPDATE / FOR SHARE 锁定")
    _check_functions(stmt)
    resolved, scope = _resolve_tables(stmt, allowed)
    _expand_stars(stmt, resolved, scope)
    _check_columns(stmt, resolved, scope)
    limit = _enforce_limit(stmt, max_rows)
    return GuardedSQL(
        sql=stmt.sql(dialect="postgres"),
        tables=tuple(sorted({e.name for e in resolved})),
        columns=tuple(sorted({c.name.lower() for c in stmt.find_all(exp.Column)})),
        limit=limit,
        statement_timeout_ms=statement_timeout_ms,
    )
