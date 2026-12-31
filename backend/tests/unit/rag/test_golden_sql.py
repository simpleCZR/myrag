import json
from pathlib import Path

import pytest

from app.core.eval.golden_sql import (
    GoldenSqlError, canonical, load_golden_sql, parse_line,
)
from app.core.rag.tables.query import RegistryRow
from app.core.rag.tables.sql_guard import AllowedTable

BACKEND_ROOT = Path(__file__).resolve().parents[3]
DEFAULT = BACKEND_ROOT / "eval" / "golden_sql.jsonl"
ORDERS = {"name": "orders", "columns": ["order_id", "amount", "order_date"], "schema": "public", "dsn_alias": "biz"}


def _line(**over):
    base = {"id": "t-1", "question": "订单金额", "tables": [ORDERS],
            "expected_sql": "SELECT orders.amount FROM orders LIMIT 200", "table_name": None, "tags": [], "note": ""}
    base.update(over)
    return json.dumps(base, ensure_ascii=False)


def test_default_set_loads_and_is_self_consistent():          # 评测集自身先过一遍：能加载、每条标准答案都过护栏
    items = load_golden_sql(DEFAULT)
    assert len(items) >= 13
    ids = [i.id for i in items]
    assert len(set(ids)) == len(ids) and len({i.question for i in items}) == len(items)
    assert len({i.expected_sql for i in items}) == len(items)      # 答案不重复（题不重复才有意义）
    for i in items:
        assert i.tags and i.tables, i.id
        assert i.table_name is None or i.table_name in {t.name for t in i.tables}
    tags = {t for i in items for t in i.tags}
    assert {"simple", "filter", "aggregate", "time", "join", "having", "limit", "hint", "no-limit"} <= tags
    for i in items:
        if "no-limit" in i.tags:
            assert "limit" not in i.expected_sql.lower()           # 这条题就是考护栏补 LIMIT
        if "hint" in i.tags:
            assert i.table_name is not None


def test_rows_and_allowed_follow_tables():
    items = load_golden_sql(DEFAULT)
    item = next(i for i in items if len(i.tables) == 2)
    assert all(isinstance(r, RegistryRow) for r in item.rows) and [r.table_name for r in item.rows] == [t.name for t in item.tables]
    assert [c["name"] for c in item.rows[0].columns] == [c.partition(" # ")[0] for c in item.tables[0].columns]   # 消费者按字典读：形状必须对
    assert all(isinstance(v, AllowedTable) for v in item.allowed.values()) and set(item.allowed) == {t.name for t in item.tables}
    assert next(i for i in items if "hint" in i.tags).table_name == "products"


@pytest.mark.parametrize("over, msg", [
    ({"id": " "}, "id 不能为空"),
    ({"question": " "}, "question 不能为空"),
    ({"tables": []}, "tables 不能为空"),
    ({"tables": [{"name": "orders", "columns": ["a", "a"]}]}, "有重复项"),
    ({"tables": [{"name": " "}]}, "tables.name 不能为空"),
    ({"tables": [{"name": "orders"}]}, "缺 columns"),
    ({"tables": [ORDERS, ORDERS]}, "重复表名"),
    ({"tables": [{"name": "orders", "columns": ["a"], "oops": 1}]}, "未知字段"),
    ({"expected_sql": " "}, "expected_sql 不能为空"),
    ({"expected_sql": "SELECT * FROM orders"}, "不要写 *"),
    ({"expected_sql": "SELECT orders.amount, orders.quantity FROM orders"}, "过不了护栏"),   # quantity 不在测试表的列里
    ({"expected_sql": "SELEC orders.amount FROM orders"}, "解析不了"),
    ({"table_name": "nope"}, "table_name 必须是 null 或 tables 里的表名之一"),
    ({"tags": "x"}, "tags 必须是非空字符串组成的数组"),
    ({"extra": 1}, "未知字段"),
])
def test_bad_line_is_rejected_with_line_number_and_reason(over, msg):
    with pytest.raises(GoldenSqlError) as e:
        parse_line(7, _line(**over))
    assert "第 7 行" in str(e.value) and msg in str(e.value), e.value


def test_not_json_and_not_object(tmp_path):
    with pytest.raises(GoldenSqlError, match="不是合法 JSON"):
        parse_line(1, "{not json")
    with pytest.raises(GoldenSqlError, match="必须是 JSON 对象"):
        parse_line(2, "[1, 2]")


def test_duplicate_id_and_empty_file(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text(_line() + "\n" + _line(question="别的题") + "\n", encoding="utf-8")
    with pytest.raises(GoldenSqlError, match="第 2 行: id 重复"):
        load_golden_sql(p)
    p.write_text("\n\n", encoding="utf-8")
    with pytest.raises(GoldenSqlError, match="评测集为空"):
        load_golden_sql(p)


def test_dump_then_load_round_trips(tmp_path):
    items = load_golden_sql(DEFAULT)
    p = tmp_path / "rt.jsonl"
    from app.core.eval.golden_sql import dump_golden_sql
    assert dump_golden_sql(items, p) == len(items)
    assert load_golden_sql(p) == items


def test_canonical_ignores_case_quotes_and_spacing():
    assert canonical("select a from t limit 200") == canonical("SELECT a FROM t LIMIT 200")
    assert canonical("SELECT 'x' AS y FROM t") == canonical("select 'x' as y from t")


def test_column_comment_is_parsed_into_rows_and_allowed():
    import json
    from app.core.eval.golden_sql import parse_line
    line = json.dumps({"id": "c-01", "question": "问", "tables": [{"name": "orders", "columns": ["amount # 订单总金额（元）", "qty"], "schema": "public", "dsn_alias": "biz"}],
                       "expected_sql": "SELECT orders.amount FROM orders LIMIT 5", "table_name": "orders", "tags": ["simple"], "note": "注释解析"}, ensure_ascii=False)
    item = parse_line(line_no=1, line=line)  # 走真实加载路径
    rows = item.rows[0].columns
    assert [c["name"] for c in rows] == ["amount", "qty"] and rows[0]["comment"] == "订单总金额（元）" and rows[1]["comment"] == ""
    assert item.allowed["orders"].columns == {"amount", "qty"}  # 白名单只认 # 前的列名


def test_duplicate_column_name_after_comment_is_rejected():
    import pytest
    from app.core.eval.golden_sql import GoldenSqlError, _str_list
    with pytest.raises(GoldenSqlError, match="列名"):
        _str_list({"columns": ["a", "a # 注释"]}, "columns", "L1")
    with pytest.raises(GoldenSqlError, match="列名"):
        _str_list({"columns": [" # 注释"]}, "columns", "L1")


def test_canonical_uses_allowed_to_treat_aliases_and_unqualified_columns_as_equal():
    from app.core.eval.golden_sql import _FALLBACKS
    from app.core.rag.tables.sql_guard import AllowedTable
    allowed = {"orders": AllowedTable("orders", ("order_id", "amount", "customer_id"), "public", "biz"), "customers": AllowedTable("customers", ("customer_id", "name"), "public", "biz")}
    _FALLBACKS.clear()
    a = canonical("SELECT o.amount FROM orders AS o ORDER BY o.amount DESC LIMIT 5", allowed)
    assert a == canonical("SELECT amount FROM orders ORDER BY amount DESC LIMIT 5", allowed)  # 未限定列 + ORDER BY 输出别名
    assert a != canonical("SELECT orders.amount FROM orders ORDER BY orders.amount ASC LIMIT 5", allowed)  # DESC ≠ ASC：方向是语义，归一不能抹
    assert canonical("SELECT amount FROM orders ORDER BY amount ASC LIMIT 5", allowed) == canonical("SELECT amount FROM orders ORDER BY amount LIMIT 5", allowed)  # 去 ASC：ASC 与不写等价
    assert a != canonical("SELECT orders.order_id FROM orders ORDER BY orders.amount DESC LIMIT 5", allowed)  # 列不同 ≠
    assert a != canonical("SELECT orders.amount FROM orders ORDER BY orders.amount DESC LIMIT 6", allowed)  # LIMIT 不同 ≠
    assert a != canonical("SELECT orders.amount FROM orders AS o JOIN orders AS o2 ON o.order_id = o2.order_id ORDER BY o.amount DESC LIMIT 5", allowed)  # 多了 JOIN ≠
    j = "SELECT o.order_id FROM orders AS o JOIN customers AS c ON o.customer_id = c.customer_id WHERE c.name = 'x'"
    assert canonical(j, allowed) == canonical("SELECT orders.order_id FROM orders JOIN customers ON orders.customer_id = customers.customer_id WHERE customers.name = 'x'", allowed)  # JOIN 别名.列 → 表名.列
    assert "orders.amount" in a and _FALLBACKS == []  # 白名单真的用来限定列了（不是回退）


def test_canonical_without_allowed_only_normalizes_surface_without_guessing():
    c = canonical
    assert c("SELECT o.a FROM t AS o LIMIT 200") == c("SELECT a FROM t LIMIT 200") == c("SELECT t.a FROM t LIMIT 200")  # 单表：别名映射 + 未限定补全
    assert c("SELECT o.a FROM t1 AS o JOIN t2 ON o.id = t2.id") == c("SELECT t1.a FROM t1 JOIN t2 ON t1.id = t2.id")  # 多表：别名映射照做
    assert c("SELECT a FROM t1 JOIN t2 ON t1.id = t2.id") != c("SELECT t1.a FROM t1 JOIN t2 ON t1.id = t2.id")  # 多表未限定列：无 schema 不猜归属
    assert c("SELECT DATE_TRUNC('MONTH', order_date) AS month FROM orders GROUP BY month") == c("SELECT DATE_TRUNC('month', order_date) AS month FROM orders GROUP BY month")  # 不进 qualify，别名展开不回退
