"""table_query 链路（1-8，红线 2）：schema_registry（RLS 会话取 enabled 行）→ schema linking → light 模型生成 SQL
→ sql_guard 三道护栏 → 只读业务库执行 → 带列注释的结果。本模块不登记工具（builtin.py 在 MB5-3 做），不碰 SSE。
失败一律返回文本交回模型（§3.4.5 第二层）：护栏拒绝带原因，模型可改写；执行失败 = 跳过精确路。
D26：owner_dept 非空的登记行，在用户-部门映射落地前不可访问（fail closed，红线 8）。
业务库不走 RLS 会话（engine.session_scope）：按 dsn_alias 建小池 asyncpg 引擎，事务内 SET LOCAL statement_timeout。"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.agent.prompts import load_prompt
from app.core.config.settings import get_settings
from app.core.db import session_scope
from app.core.db.models import SchemaRegistry
from app.core.models import factory
from app.core.rag.tables.sql_guard import AllowedTable, SqlRejected, allowed_from_registry, guard

logger = logging.getLogger(__name__)
MAX_TABLES_IN_PROMPT = 5        # schema linking 最多给模型几张表
MAX_TEXT_ROWS = 30              # 给模型看的行数上限；.table 里保留全部（≤ max_rows）
PROMPT_NAME = "text2sql_sql"


class TableText(str):
    """给模型看的文本 + .table 结构（列 / 行 / SQL / 表 / prompt_ver）。MB5-3 的 tool_node 读 .table 写 state.table_results。"""

    def __new__(cls, text: str, table: dict[str, Any]):
        self = super().__new__(cls, text)
        self.table = table
        return self


@dataclass(frozen=True)
class RegistryRow:
    """schema_registry 一行的整理形状：table_name 可带 schema；columns = [{name, type, comment}]。"""
    table_name: str
    dsn_alias: str
    columns: list[dict]

    @property
    def name(self) -> str:
        return self.table_name.lower().rpartition(".")[2]

    @property
    def comments(self) -> dict[str, str]:
        return {str(c.get("name", "")).lower(): str(c.get("comment") or "") for c in self.columns}


def _to_registry_rows(orm_rows: Any) -> list[RegistryRow]:
    """ORM 行 → RegistryRow；enabled 与 D26（owner_dept 非空不可访问）在这里过滤，便于单测不连库。"""
    out: list[RegistryRow] = []
    for r in orm_rows:
        if not getattr(r, "enabled", False) or getattr(r, "owner_dept", ""):
            continue
        cols = [c for c in (r.columns or []) if isinstance(c, dict) and c.get("name")]
        if cols:
            out.append(RegistryRow(r.table_name, r.dsn_alias, cols))
    return out


async def load_registry(tenant_id: str | None) -> list[RegistryRow]:
    """RLS 会话里取本租户 enabled 的登记行；查不到 = 本租户没有（与 kb_visible 同一原则，不泄露别人有没有）。"""
    if tenant_id is None:
        return []
    async with session_scope(tenant_id) as s:
        rows = (await s.execute(
            select(SchemaRegistry).where(SchemaRegistry.enabled.is_(True)).order_by(SchemaRegistry.table_name))).scalars().all()
    return _to_registry_rows(rows)


def to_allowed(rows: list[RegistryRow]) -> dict[str, AllowedTable]:
    return allowed_from_registry((r.table_name, r.dsn_alias, [c["name"] for c in r.columns]) for r in rows)


def pick_tables(question: str, rows: list[RegistryRow], hint: str | None = None) -> list[RegistryRow]:
    """schema linking 先行（红线 2）。hint 命中即只给它；否则按表名 / 列名 / 列注释与问题的重合度打分，取前 MAX，
    命中不足 MAX 张时用其余表按登记顺序补齐；全零则把前几张整表给模型选（调用方已保证 rows 非空）。"""
    if hint:
        h = hint.strip().lower()
        return [r for r in rows if r.name == h or r.table_name.lower() == h]
    q = question.lower()
    tokens = set(re.findall(r"[a-z0-9_]+", q))

    def score(r: RegistryRow) -> int:
        s = 3 if r.name in tokens else 0
        for c in r.columns:
            n = str(c["name"]).lower()
            s += 2 if n in tokens else (1 if n in q else 0)
            cm = str(c.get("comment") or "")
            if cm and cm in question:
                s += 1
        return s

    ranked = sorted(rows, key=score, reverse=True)
    hits = [r for r in ranked if score(r) > 0][:MAX_TABLES_IN_PROMPT]
    if not hits:
        return rows[:MAX_TABLES_IN_PROMPT]
    # D50：命中但不足 MAX 张时用其余表按登记顺序补齐——部分命中比全不命中更危险
    # （distinct-01：注释“商品名称”命中 products 就只剩 products，customers/orders 看不到，模型只能编连接键）
    chosen = {id(r) for r in hits}
    rest = [r for r in rows if id(r) not in chosen]
    return hits + rest[: MAX_TABLES_IN_PROMPT - len(hits)]


def render_prompt(question: str, rows: list[RegistryRow]) -> tuple[str, str]:
    body, version = load_prompt(PROMPT_NAME)
    schema = "\n".join(
        f"- {r.table_name}(" + ", ".join(c["name"] + (f"  # {c.get('comment')}" if c.get("comment") else "") for c in r.columns) + ")"
        for r in rows)
    body = body.replace("{max_rows}", str(get_settings().text2sql.max_rows))
    return body.replace("{schema}", schema).replace("{question}", question), version


_MD_BACKTICK = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`")  # D56：只剥成对包裹 标识符[.标识符] 的反引号


def _strip_md_backticks(text: str) -> str:
    """模型会把规则里的 Markdown 反引号照抄进 SQL；postgres 方言里反引号非法，剥掉只会把无效 SQL 还原成模型本意。"""
    return _MD_BACKTICK.sub(r"\1", text)

def extract_sql(text: str) -> str:
    text = _strip_md_backticks(text)  # D56
    m = re.search(r"(?is)```sql[ \t]*(?:\r?\n[ \t]*)?(?:sql[ \t]*\r?\n)?(.*?)```", text, re.S)
    sql = (m.group(1) if m else text).strip()
    return sql.rstrip(";").strip()


def normalize_dsn(dsn: str) -> str:
    dsn = dsn.strip()
    if dsn.startswith("postgresql+"):
        return dsn
    if dsn.startswith("postgresql://"):
        return "postgresql+asyncpg://" + dsn[len("postgresql://"):]
    raise RuntimeError("只支持 PostgreSQL 业务库 DSN（postgresql://…）")


_engines: dict[str, AsyncEngine] = {}


def get_business_engine(alias: str) -> AsyncEngine:
    """按 dsn_alias 取/建小池引擎。DSN 不在配置里 = 未配即不可用（红线 18），不猜默认值。"""
    if alias in _engines:
        return _engines[alias]
    dsn = get_settings().database.business_dsns.get(alias)
    if not dsn:
        raise RuntimeError(f"业务库 {alias!r} 未配置 business_dsns")
    engine = create_async_engine(normalize_dsn(dsn), pool_size=2, max_overflow=2, pool_pre_ping=True)
    _engines[alias] = engine
    return engine


async def dispose_business_engines() -> None:
    for e in _engines.values():
        await e.dispose()
    _engines.clear()


def _jsonable(v: Any) -> Any:
    if isinstance(v, Decimal):
        return str(v)                 # 金额不舍入：保留原精度，由模型读
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if isinstance(v, (bytes, memoryview)):
        return bytes(v).hex()
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


async def execute_readonly(alias: str, sql: str, *, timeout_ms: int, max_rows: int) -> tuple[list[str], list[list]]:
    """只读执行：事务内 SET LOCAL statement_timeout（护栏第三道的另一半）；行数 ≤ max_rows。SQL 已过护栏。"""
    engine = get_business_engine(alias)
    async with engine.connect() as conn:
        async with conn.begin():
            await conn.execute(text("SET LOCAL statement_timeout = :ms"), {"ms": int(timeout_ms)})
            res = await conn.execute(text(sql))
            if not res.returns_rows:
                return [], []
            keys = list(res.keys())
            rows = (await res.fetchmany(max_rows))[:max_rows]
    return keys, [[_jsonable(v) for v in row] for row in rows]


def render_table(cols: list[str], comments: dict[str, str], rows: list[list], total: int) -> str:
    header = [f"{c}（{comments[c.lower()]}）" if comments.get(c.lower()) else c for c in cols]
    shown = rows[:MAX_TEXT_ROWS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in shown]
    if total > len(shown):
        lines.append(f"（共 {total} 行，只显示前 {len(shown)} 行）")
    return "\n".join(lines)


async def generate_sql(question: str, rows: list[RegistryRow], model: Any) -> tuple[str, str]:
    """渲染提示词 → 模型 → 提取 SQL 文本（未过护栏）。返回 (sql, prompt_version)。
    run_table_query 与 app.core.eval.runner_sql 共用；model 由调用方用 factory.get_chat_model(llm_role) 取。"""
    prompt, version = render_prompt(question, rows)
    resp = await model.ainvoke(prompt)
    content = resp.content if isinstance(resp.content, str) else str(resp.content)
    return extract_sql(content), version


async def run_table_query(question: str, table_name: str | None, tenant_id: str | None) -> str:
    """入口（builtin.table_query 在 MB5-3 调它）。永远返回 str：TableText（成功）或说明文本（任何失败）。"""
    cfg = get_settings().text2sql
    if not cfg.enabled:
        return "精确数据查询未启用。"
    rows = await load_registry(tenant_id)
    if not rows:
        return "当前租户没有登记可查询的业务表。"
    chosen = pick_tables(question, rows, table_name)
    if not chosen:
        return f"表 {table_name} 未登记或无权访问。"
    model = factory.get_chat_model(cfg.llm_role)
    if model is None:
        return "SQL 生成模型未配置，精确数据查询不可用。"
    sql_text, version = await generate_sql(question, chosen, model)
    try:
        g = guard(sql_text, to_allowed(chosen), max_rows=cfg.max_rows, statement_timeout_ms=cfg.statement_timeout_ms)
    except SqlRejected as e:
        return f"生成的 SQL 被护栏拒绝（{e.reason}）。请换一种问法。"
    if not g.tables:
        return "查询没有引用任何业务表，无法执行。"
    used = next(r for r in chosen if r.name in g.tables)
    try:
        cols, data = await execute_readonly(used.dsn_alias, g.sql, timeout_ms=g.statement_timeout_ms, max_rows=cfg.max_rows)
    except Exception as e:  # noqa: BLE001 —— 执行失败跳过精确路，不让轮次中断
        logger.warning("table_query 执行失败 tables=%s: %s: %s", g.tables, type(e).__name__, e)
        return "业务库查询失败，精确数据暂不可用。请基于已有信息作答。"
    comments: dict[str, str] = {}
    for r in chosen:
        comments.update(r.comments)
    if not data:
        return TableText("查询成功，但没有匹配的行。", {"columns": cols, "rows": [], "sql": g.sql, "tables": list(g.tables), "prompt_ver": version})
    return TableText(render_table(cols, comments, data, len(data)) + f"\n\n（SQL：{g.sql}）",
                     {"columns": cols, "rows": data, "sql": g.sql, "tables": list(g.tables), "prompt_ver": version})
