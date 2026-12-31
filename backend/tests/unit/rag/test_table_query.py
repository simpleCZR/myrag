"""table_query 链路：registry 整理、schema linking、提示词、SQL 提取、护栏衔接、执行失败路径。模型与执行器全部替身，不连库。"""
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.core.config.settings import Settings, Text2SqlConfig
from app.core.rag.tables import query as q
from app.core.rag.tables.query import RegistryRow

ROWS = [
    RegistryRow("public.orders", "erp", [{"name": "price", "type": "numeric", "comment": "单价（元）"}, {"name": "qty", "type": "int", "comment": ""}]),
    RegistryRow("customers", "erp", [{"name": "name", "type": "text", "comment": ""}]),
    RegistryRow("public.payroll", "crm", [{"name": "salary", "type": "numeric", "comment": "工资"}]),
]


class FakeModel:
    def __init__(self, content: str) -> None:
        self.content, self.calls, self.last = content, 0, ""

    async def ainvoke(self, prompt: str):
        self.calls += 1
        self.last = prompt
        return SimpleNamespace(content=self.content)


class FakeExec:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result, self.error, self.calls = result or (["price"], [["9.50"], [3]]), error, []

    async def __call__(self, alias, sql, *, timeout_ms, max_rows):
        self.calls.append((alias, sql, timeout_ms, max_rows))
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def wiring(monkeypatch):
    """开关打开；registry 固定；模型与执行器由测试注入。"""
    monkeypatch.setattr(q, "get_settings", lambda: Settings(text2sql=Text2SqlConfig(enabled=True)))
    monkeypatch.setattr(q, "load_registry", _async(ROWS))
    model, ex = FakeModel("```sql\nselect price from orders where qty > 2\n```"), FakeExec()
    monkeypatch.setattr(q.factory, "get_chat_model", lambda role: model)
    monkeypatch.setattr(q, "execute_readonly", ex)
    return SimpleNamespace(model=model, ex=ex, set_model=lambda m: monkeypatch.setattr(q.factory, "get_chat_model", lambda role: m),
                           set_exec=lambda e: monkeypatch.setattr(q, "execute_readonly", e), set_rows=lambda r: monkeypatch.setattr(q, "load_registry", _async(r)))


def _async(value):
    async def _f(*a, **k):
        return value
    return _f


# ───────── 入口的失败路径（全部返回文本，不抛） ─────────
async def test_disabled_short_circuits(wiring, monkeypatch):
    monkeypatch.setattr(q, "get_settings", lambda: Settings(text2sql=Text2SqlConfig(enabled=False)))
    out = await q.run_table_query("x", None, "t1")
    assert "未启用" in out and wiring.model.calls == 0 and not wiring.ex.calls


async def test_no_registry(wiring):
    wiring.set_rows([])
    assert "没有登记" in await q.run_table_query("x", None, "t1")


async def test_hint_unknown_table(wiring):
    assert "未登记或无权访问" in await q.run_table_query("x", "payroll_x", "t1") and wiring.model.calls == 0


async def test_model_missing(wiring):
    wiring.set_model(None)
    assert "未配置" in await q.run_table_query("x", None, "t1")


async def test_guard_rejection_is_text_with_reason(wiring):
    wiring.model.content = "select salary from payroll"
    out = await q.run_table_query("工资", "orders", "t1")
    assert isinstance(out, str) and "护栏拒绝" in out and not wiring.ex.calls   # hint=orders：payroll 不在白名单 → 护栏拒


async def test_execution_failure_skips_precise_path(wiring):
    wiring.set_exec(FakeExec(error=RuntimeError("connection refused")))
    out = await q.run_table_query("单价", None, "t1")
    assert "业务库查询失败" in out and not isinstance(out, q.TableText)


async def test_query_without_tables(wiring):
    wiring.model.content = "```sql\nselect 1\n```"
    assert "没有引用任何业务表" in await q.run_table_query("x", None, "t1")


# ───────── 成功路径 ─────────
async def test_success_returns_table_text_with_comments_and_limit(wiring):
    out = await q.run_table_query("数量大于 2 的单价", None, "t1")
    assert isinstance(out, q.TableText)
    alias, sql, timeout_ms, max_rows = wiring.ex.calls[0]
    assert alias == "erp" and timeout_ms == 5000 and max_rows == 200
    assert "LIMIT 200" in sql and sql.upper().startswith("SELECT")
    assert "price（单价（元））" in out and "9.50" in out and "3" in out
    assert out.table["rows"] == [["9.50"], [3]] and out.table["tables"] == ["orders"] and out.table["prompt_ver"] == "5"


async def test_hint_selects_that_table_only(wiring):
    wiring.model.content = "```sql\nselect name from customers\n```"
    out = await q.run_table_query("客户", "customers", "t1")
    assert out.table["tables"] == ["customers"] and "public.orders" not in wiring.model.last and "customers(" in wiring.model.last


async def test_empty_result_is_table_text(wiring):
    wiring.set_exec(FakeExec(result=(["price"], [])))
    out = await q.run_table_query("单价", None, "t1")
    assert "没有匹配的行" in out and out.table["rows"] == []


# ───────── 纯函数 ─────────
def test_to_registry_rows_filters_disabled_and_owner_dept():
    rows = [SimpleNamespace(table_name="a", dsn_alias="x", columns=[{"name": "id"}], enabled=True, owner_dept=""),
            SimpleNamespace(table_name="b", dsn_alias="x", columns=[{"name": "id"}], enabled=False, owner_dept=""),
            SimpleNamespace(table_name="c", dsn_alias="x", columns=[{"name": "id"}], enabled=True, owner_dept="finance"),
            SimpleNamespace(table_name="d", dsn_alias="x", columns=[], enabled=True, owner_dept="")]
    assert [r.table_name for r in q._to_registry_rows(rows)] == ["a"]


def test_pick_tables_scores_columns():
    names = [r.name for r in q.pick_tables("单价 price 多少", ROWS)]
    assert names[0] == "orders"  # 列注释“单价”命中，排最前
    assert names[1:] == [r.name for r in ROWS if r.name != "orders"]  # D50：命中不足 MAX 张时其余表按登记顺序补齐
    names = [r.name for r in q.pick_tables("工资", ROWS)]
    assert names[0] == "payroll"      # 列注释命中
    assert names[1:] == [r.name for r in ROWS if r.name != "payroll"]  # D50：命中不足 MAX 张时其余表按登记顺序补齐
    assert [r.name for r in q.pick_tables("完全无关", ROWS)] == ["orders", "customers", "payroll"]   # 全零 → 前 N


def test_pick_tables_hint_matches_schema_qualified_and_bare():
    assert q.pick_tables("x", ROWS, "orders")[0].name == "orders"
    assert q.pick_tables("x", ROWS, "public.orders")[0].name == "orders"
    assert q.pick_tables("x", ROWS, "nope") == []


def test_render_prompt_fills_schema_and_question():
    text, version = q.render_prompt("单价多少", ROWS[:1])
    assert version == "5" and "{schema}" not in text and "{question}" not in text and "{max_rows}" not in text
    assert "public.orders(price  # 单价（元）, qty)" in text and "用户问题：单价多少" in text


def test_extract_sql_variants():
    assert q.extract_sql("说明\n```sql\nselect 1;\n```\n完") == "select 1"
    assert q.extract_sql("select 2") == "select 2"
    assert q.extract_sql("```sql\nSELECT a FROM t\n```") == "SELECT a FROM t"


def test_normalize_dsn():
    assert q.normalize_dsn("postgresql://u:p@h/db") == "postgresql+asyncpg://u:p@h/db"
    assert q.normalize_dsn("postgresql+asyncpg://u:p@h/db") == "postgresql+asyncpg://u:p@h/db"
    with pytest.raises(RuntimeError):
        q.normalize_dsn("mysql://u:p@h/db")


def test_render_table_truncates_and_labels():
    rows = [[i] for i in range(40)]
    out = q.render_table(["price"], {"price": "元"}, rows, len(rows))
    assert out.count("\n|") == 31 and "共 40 行，只显示前 30 行" in out and "price（元）" in out


def test_jsonable_preserves_decimal_and_dates():
    from datetime import date
    assert q._jsonable(Decimal("9.50")) == "9.50" and q._jsonable(date(2026, 1, 2)) == "2026-01-02" and q._jsonable(None) is None and q._jsonable(b"\x01") == "01"


def test_table_text_is_str_with_table_attr():
    t = q.TableText("abc", {"rows": []})
    assert isinstance(t, str) and t + "d" == "abcd" and t.table == {"rows": []}


def test_extract_sql_tolerates_stray_sql_line_in_fence():
    # 真模型（glm-4-flash）会把围栏标记再写一行：```sql / sql / SELECT ...
    from app.core.rag.tables.query import extract_sql

    text = "```sql\nsql\nSELECT amount\nFROM orders\n```"
    assert extract_sql(text) == "SELECT amount\nFROM orders"


def test_extract_sql_fence_marker_case_insensitive():
    from app.core.rag.tables.query import extract_sql

    assert extract_sql("```SQL\nSELECT COUNT(customer_id) FROM customers\n```") == "SELECT COUNT(customer_id) FROM customers"


def test_extract_sql_does_not_eat_sql_prefixed_identifier():
    from app.core.rag.tables.query import extract_sql

    assert extract_sql("```sql\nSELECT sql_log.id FROM sql_log\n```") == "SELECT sql_log.id FROM sql_log"


def _registry_rows():  # 真实登记表行（orders/customers/products），不手搓 RegistryRow
    from pathlib import Path
    from app.core.eval.golden_sql import load_golden_sql
    seen = {}
    for it in load_golden_sql(Path(__file__).resolve().parents[3] / "eval" / "golden_sql.jsonl"):
        for r in it.rows: seen.setdefault(r.table_name, r)
    return list(seen.values())


def test_pick_tables_fills_up_to_max_when_hits_are_partial():
    from app.core.rag.tables.query import pick_tables
    rows = _registry_rows()
    names = [r.table_name for r in pick_tables("华东区客户买过哪些商品？去重后只返回商品名称，按商品名称升序排序", rows)]
    assert names[0] == "products"  # 注释“商品名称”命中，排最前
    assert set(names) == {"products", "customers", "orders"} and len(names) == len(rows)  # 其余按登记顺序补齐（不足 MAX 全给）


def test_pick_tables_all_zero_returns_registry_order():
    from app.core.rag.tables.query import pick_tables
    rows = _registry_rows()
    assert [r.table_name for r in pick_tables("zzz qq 不含任何登记词", rows)] == [r.table_name for r in rows]


def test_pick_tables_hint_returns_only_that_table():
    from app.core.rag.tables.query import pick_tables
    assert [r.table_name for r in pick_tables("华东区客户买过哪些商品？", _registry_rows(), "orders")] == ["orders"]


def test_pick_tables_never_exceeds_max():
    from app.core.rag.tables.query import MAX_TABLES_IN_PROMPT, pick_tables
    assert len(pick_tables("订单 orders 商品名称 customers", _registry_rows() * 3)) <= MAX_TABLES_IN_PROMPT  # 登记重复也不超过 MAX


def test_extract_sql_strips_markdown_backticks_around_identifiers():
    from app.core.rag.tables.query import extract_sql
    out = extract_sql("SQL 如下：\n```sql\nSELECT SUM(`orders.amount`) AS total, COUNT(*) AS n FROM `orders`\n```")
    assert "`" not in out and out.startswith("SELECT SUM(orders.amount)"), out  # 反引号包裹的 表名.列名 / 表名 被剥掉
    assert extract_sql("SELECT 'a`b' AS s") == "SELECT 'a`b' AS s"  # 字串里落单的反引号不动
