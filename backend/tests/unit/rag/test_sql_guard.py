"""Text2SQL 三道护栏（红线 2）：护栏负例 100% 拦截。纯 AST，不连库；白名单形状与 schema_registry 一致。"""
import pytest

from app.core.rag.tables.sql_guard import AllowedTable, SqlRejected, allowed_from_registry, guard

MAX_ROWS, TIMEOUT = 100, 2000
ORDERS = AllowedTable("orders", {"id", "qty", "price", "amount", "customer_id", "created_at"}, schema="public", dsn_alias="erp")
CUSTOMERS = AllowedTable("customers", {"id", "name", "dept"}, dsn_alias="erp")
ALLOWED = {"orders": ORDERS, "customers": CUSTOMERS}


def run(sql: str, allowed=None):
    return guard(sql, allowed if allowed is not None else ALLOWED, max_rows=MAX_ROWS, statement_timeout_ms=TIMEOUT)


# ───────── 通过：三道护栏改写而不拒绝 ─────────
def test_simple_select_gets_limit():
    g = run("select price from orders")
    assert g.limit == MAX_ROWS and g.tables == ("orders",) and g.columns == ("price",)
    assert "LIMIT 100" in g.sql and g.statement_timeout_ms == TIMEOUT


def test_small_limit_kept():
    assert run("select price from orders limit 10").limit == 10


def test_oversized_limit_capped():
    g = run("select price from orders limit 100000")
    assert g.limit == MAX_ROWS and "LIMIT 100" in g.sql


def test_non_literal_limit_replaced():
    assert run("select price from orders limit 50 + 50").limit == MAX_ROWS


def test_offset_kept_when_limit_added():
    g = run("select id from orders order by id offset 5")
    assert "OFFSET 5" in g.sql and "LIMIT 100" in g.sql


def test_star_expands_to_registered_columns():
    g = run("select * from orders")
    assert "*" not in g.sql and all(c in g.sql for c in ("price", "customer_id", "created_at")) and g.limit == MAX_ROWS


def test_alias_star_expands():
    g = run("select o.* from orders o")
    assert "o.price" in g.sql and "*" not in g.sql


def test_join_with_aliases_and_qualified_columns():
    g = run("select o.price, c.name from orders o join customers c on o.customer_id = c.id where c.dept = 'sales' limit 5")
    assert g.tables == ("customers", "orders") and g.limit == 5 and set(g.columns) == {"price", "name", "customer_id", "id", "dept"}


def test_aggregate_and_having():
    g = run("select customer_id, sum(amount) as total from orders group by customer_id having sum(amount) > 100")
    assert "SUM(amount)" in g.sql and g.limit == MAX_ROWS


def test_order_by_select_alias_allowed():
    assert run("select price as p from orders order by p").limit == MAX_ROWS


def test_count_star_kept():
    g = run("select count(*) from orders")
    assert "COUNT(*)" in g.sql


def test_cte_tables_checked_and_cte_columns_ok():
    g = run("with t as (select id, price from orders) select t.price from t")
    assert g.tables == ("orders",)


def test_qualified_schema_matching_registry_ok():
    assert run("select price from public.orders").tables == ("orders",)


def test_unqualified_table_with_registry_schema_ok():
    assert run("select name from customers").tables == ("customers",)


def test_select_without_from_allowed():
    assert run("select 1").tables == ()


# ───────── 拒绝：第一道（只读单条） ─────────
@pytest.mark.parametrize("sql", [
    "select price from orders; drop table orders",
    "update orders set price = 0",
    "delete from orders",
    "insert into orders (price) values (1)",
    "drop table orders",
    "truncate orders",
    "select price into new_t from orders",
    "select price from orders for update",
    "select id from orders union select id from customers",
    "explain select * from orders",
    "show tables",
    "set statement_timeout = 0",
    "select from where",
    ";",
    "   ",
    "",
])
def test_rejected_shape(sql):
    with pytest.raises(SqlRejected):
        run(sql)


@pytest.mark.parametrize("sql", [
    "select pg_sleep(10) from orders",
    "select pg_read_file('/etc/passwd')",
    "select set_config('x', 'y', false)",
    "select current_setting('is_superuser')",
    "select current_user",
    "select lo_import('/etc/passwd')",
    "select * from dblink('host=evil', 'select 1') as t(x int)",
])
def test_rejected_functions(sql):
    with pytest.raises(SqlRejected):
        run(sql)


# ───────── 拒绝：第二道（白名单） ─────────
def test_unknown_table():
    with pytest.raises(SqlRejected, match="未登记"):
        run("select * from payroll")


def test_system_catalog():
    with pytest.raises(SqlRejected, match="系统目录"):
        run("select * from pg_catalog.pg_tables")


def test_catalog_reference():
    with pytest.raises(SqlRejected, match="跨库"):
        run("select price from otherdb.public.orders")


def test_wrong_schema():
    with pytest.raises(SqlRejected, match="schema"):
        run("select price from hr.orders")


def test_unknown_column():
    with pytest.raises(SqlRejected, match="列 salary"):
        run("select salary from orders")


def test_unknown_column_in_where():
    with pytest.raises(SqlRejected):
        run("select price from orders where bonus > 1")


def test_column_via_unknown_alias():
    with pytest.raises(SqlRejected):
        run("select x.price from orders o")


def test_unknown_column_via_alias():
    with pytest.raises(SqlRejected):
        run("select o.salary from orders o")


def test_subquery_table_checked():
    with pytest.raises(SqlRejected):
        run("select price from orders where customer_id in (select id from payroll)")


def test_cross_dsn_join_rejected():
    other = {"orders": ORDERS, "customers": AllowedTable("customers", {"id"}, dsn_alias="crm")}
    with pytest.raises(SqlRejected, match="跨业务库"):
        run("select o.id from orders o join customers c on o.customer_id = c.id", other)


def test_star_without_registered_columns():
    with pytest.raises(SqlRejected, match="登记列"):
        run("select * from t", {"t": AllowedTable("t", set())})


def test_cte_reading_unknown_table():
    with pytest.raises(SqlRejected):
        run("with t as (select * from payroll) select * from t")


# ───────── 白名单整理 ─────────
def test_allowed_from_registry_parses_schema_and_lowers():
    allowed = allowed_from_registry([("Public.ERP", "erp", ["Id", "AMOUNT"])])
    t = allowed["erp"]
    assert t.schema == "public" and t.columns == {"id", "amount"} and t.dsn_alias == "erp"
    assert run("select amount from public.erp", allowed).tables == ("erp",)


def test_allowed_from_registry_without_schema():
    assert allowed_from_registry([("t", "a", ["x"])])["t"].schema is None


def test_reason_has_no_connection_info():
    with pytest.raises(SqlRejected) as e:
        run("select * from payroll")
    assert "postgresql" not in e.value.reason and e.value.reason
