import json
from types import SimpleNamespace

import pytest

from app.core.eval import runner_sql as rs
from app.core.eval import score_sql
from app.core.eval.golden_sql import GoldenSqlItem, GoldenSqlTable
from app.core.eval.runner_sql import NO_TABLE, run_golden_sql

T = GoldenSqlTable("orders", ("order_id", "amount", "order_date"), "public", "biz")
E = "SELECT orders.amount FROM orders LIMIT 200"
KW = {"max_rows": 200, "statement_timeout_ms": 5000}


def item(i, sql=E, hint="orders", tags=("t",)):
    return GoldenSqlItem(i, "订单金额", (T,), sql, hint, tags, "")


async def gen_ok(question, rows):
    return E, "v1"


def test_all_exact_and_report_is_self_contained():
    rep = asyncio_run(run_golden_sql(gen_ok, [item("a"), item("b", tags=("x",))], **KW, meta={"llm_role": "r"}))
    s = rep.summary()
    assert (s["n"], s["failed"], s["rejected"], s["guard_pass"], s["exact"]) == (2, 0, 0, 1.0, 1.0)
    assert all(r.actual_sql == E and r.prompt_version == "v1" and r.error is None and r.guard_reason is None and r.rejected_sql is None for r in rep.items)
    assert rep.summary("x")["n"] == 1 and rep.tags() == ["t", "x"]
    body = json.loads(rep.to_json())
    assert body["meta"]["llm_role"] == "r" and body["meta"]["n_items"] == 2 and body["by_tag"]["t"]["n"] == 1 and body["by_tag"]["x"]["n"] == 1  # by_tag 的值是 dict
    assert body["items"][0]["expected_sql"] == E and body["items"][0]["exact"] is True


def test_star_is_expanded_then_matches_explicit_columns():
    explicit = "SELECT orders.amount, orders.order_date, orders.order_id FROM orders LIMIT 200"

    async def gen_star(question, rows):
        return "SELECT * FROM orders LIMIT 200", "v1"

    rep = asyncio_run(run_golden_sql(gen_star, [item("s", explicit)], **KW))
    assert rep.items[0].exact is True and rep.items[0].guard_ok is True      # 生成 *、标准答案显式列：过护栏后等价


def test_guard_rejection_counts_as_model_error_not_system_fault():
    async def gen_bad(question, rows):
        return "SELECT pg_sleep(10)", "v1"

    rep = asyncio_run(run_golden_sql(gen_bad, [item("g"), item("g2")], **KW))
    for r in rep.items:
        assert r.error is None and r.guard_ok is False and r.exact is False and r.actual_sql is None and r.guard_reason
    assert isinstance(r.rejected_sql, str) and r.rejected_sql  # D43：被拒原文保留
    s = rep.summary()
    assert (s["failed"], s["rejected"], s["guard_pass"], s["exact"]) == (0, 2, 0.0, 0.0)


def test_system_fault_is_kept_out_of_denominators():
    calls = []

    async def gen_flaky(question, rows):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")       # 第一条系统故障；第二条正常
        return E, "v1"

    rep = asyncio_run(run_golden_sql(gen_flaky, [item("e"), item("ok")], **KW))
    bad, good = sorted(rep.items, key=lambda r: r.id)                     # e < ok：第一条坏、第二条好
    assert bad.error == "RuntimeError: boom" and bad.guard_ok is None and bad.exact is None and bad.ok is False
    assert good.error is None and good.exact is True and good.prompt_version == "v1"
    s = rep.summary()
    assert (s["n"], s["failed"], s["rejected"], s["exact"], s["guard_pass"]) == (2, 1, 0, 1.0, 1.0)   # 分母只算拿到结果的 1 条


def test_no_table_selected_is_a_model_side_miss(monkeypatch):
    monkeypatch.setattr(rs, "pick_tables", lambda *a: [])
    rep = asyncio_run(run_golden_sql(gen_ok, [item("n", hint=None)], **KW))
    assert rep.items[0].guard_ok is False and rep.items[0].guard_reason == NO_TABLE and rep.items[0].error is None


def test_pick_tables_exception_is_a_system_fault(monkeypatch):
    def boom(*a):
        raise ValueError("registry broken")
    monkeypatch.setattr(rs, "pick_tables", boom)
    rep = asyncio_run(run_golden_sql(gen_ok, [item("p")], **KW))
    assert rep.items[0].error == "ValueError: registry broken" and rep.items[0].guard_ok is None
    with pytest.raises(ValueError, match="评测集为空"):
        asyncio_run(run_golden_sql(gen_ok, [], **KW))


def test_gate_sql_three_outcomes():
    good = asyncio_run(run_golden_sql(gen_ok, [item(f"i{i}") for i in range(3)], **KW))
    p, reasons = score_sql.gate_sql(good, min_exact=0.9, min_n=3)
    assert p is True and "exact=1.000 >= 0.9" in reasons[0]
    p, reasons = score_sql.gate_sql(good, min_exact=0.9, min_n=4)
    assert p is None and "样本量 3 < 4" in reasons[0]

    async def gen_boom(question, rows):
        raise RuntimeError("x")
    faulty = asyncio_run(run_golden_sql(gen_boom, [item(f"i{i}") for i in range(3)], **KW))
    p, reasons = score_sql.gate_sql(faulty, min_exact=0.9, min_n=3)
    assert p is None and "系统故障 3 条" in reasons[0]

    async def gen_bad(question, rows):
        return "SELECT pg_sleep(10)", "v1"
    bad = asyncio_run(run_golden_sql(gen_bad, [item(f"i{i}") for i in range(3)], **KW))
    p, reasons = score_sql.gate_sql(bad, min_exact=0.9, min_n=3)
    assert p is False and "exact=0.000 < 0.9" in reasons[0]


class FakeModel:
    def __init__(self, content):
        self.content, self.prompts = content, []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.content)


def _one_item_file(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps({"id": "cli-1", "question": "订单金额", "tables": [{"name": "orders", "columns": ["order_id", "amount", "order_date"], "schema": "public", "dsn_alias": "biz"}],
                             "expected_sql": E, "table_name": "orders", "tags": ["t"], "note": ""}, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def test_cli_passes_and_writes_report(tmp_path):
    model = FakeModel(f"```sql\nselect orders.amount from orders\n```")
    code = score_sql.main(["--golden", str(_one_item_file(tmp_path)), "--out", str(tmp_path / "rep"), "--allow-small"], model_factory=lambda r: model)
    assert code == 0 and len(model.prompts) == 1 and "订单金额" in model.prompts[0]
    (report,) = (tmp_path / "rep").glob("sql_*.json")
    body = json.loads(report.read_text(encoding="utf-8"))
    assert body["summary"]["exact"] == 1.0 and body["meta"]["prompt_version"] == ["5"] and body["items"][0]["actual_sql"] == E


def test_cli_exit_codes_inconclusive(tmp_path, capsys):
    assert score_sql.main(["--golden", str(_one_item_file(tmp_path)), "--allow-small"], model_factory=lambda r: None) == 2
    assert "模型未配置" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "oops": 1}\n', encoding="utf-8")
    assert score_sql.main(["--golden", str(bad), "--allow-small"], model_factory=lambda r: FakeModel("")) == 2
    assert "未知字段" in capsys.readouterr().err


def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)


def test_cli_meta_records_model_name(tmp_path):
    class NamedModel(FakeModel):
        model_name = "stub-x"

    model = NamedModel(f"```sql\nselect orders.amount from orders\n```")
    code = score_sql.main(["--golden", str(_one_item_file(tmp_path)), "--out", str(tmp_path / "rep"), "--allow-small"], model_factory=lambda r: model)
    assert code == 0
    (report,) = (tmp_path / "rep").glob("sql_*.json")
    body = json.loads(report.read_text(encoding="utf-8"))
    assert body["meta"]["model"] == "stub-x" and body["meta"]["llm_role"]  # D58：报告记下实际跑的模型
    assert score_sql._model_name(FakeModel("")) == "FakeModel" and score_sql._model_name(None) == "NoneType"  # 没有属性的桩退到类名
