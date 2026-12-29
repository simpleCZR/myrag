"""golden_set.jsonl 的加载与校验：合法行、8 类坏行带行号报错、往返一致、重复 id / 空文件拒绝。"""

import json

import pytest

from app.core.eval.golden import GoldenItem, GoldenSetError, dump_golden, load_golden, parse_line

GOOD = {
    "id": "q1",
    "query": "年假申请流程",
    "kb_ids": ["kb-hr"],
    "relevant_chunk_ids": ["c-1", "c-2"],
    "tags": ["keyword"],
    "route": "rag",
}


def test_parses_valid_line_with_defaults():
    item = parse_line(1, json.dumps(GOOD, ensure_ascii=False))
    assert item == GoldenItem("q1", "年假申请流程", ("kb-hr",), ("c-1", "c-2"), (), "rag", ("keyword",), "")
    doc_only = parse_line(1, json.dumps({"id": "q2", "query": "q", "kb_ids": ["k"], "relevant_doc_ids": ["d"]}))
    assert doc_only.relevant_doc_ids == ("d",) and doc_only.route is None and doc_only.tags == ()


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"kb_ids": []}, "kb_ids"),
        ({"relevant_chunk_ids": [], "relevant_doc_ids": []}, "至少填一个"),
        ({"relevant_chunk_ids": ["c", "c"]}, "重复项"),
        ({"tags": ["a", "a"]}, "重复项"),
        ({"route": "sql"}, "route"),
        ({"query": "  "}, "query"),
        ({"extra": 1}, "未知字段"),
        ({"relevant_chunk_ids": "c-1"}, "数组"),
    ],
)
def test_rejects_bad_rows_with_line_number(patch: dict, msg: str):
    with pytest.raises(GoldenSetError, match=msg) as ei:
        parse_line(7, json.dumps({**GOOD, **patch}, ensure_ascii=False))
    assert "第 7 行" in str(ei.value)


def test_rejects_non_json_and_non_object():
    with pytest.raises(GoldenSetError, match="JSON"):
        parse_line(1, "{not json")
    with pytest.raises(GoldenSetError, match="对象"):
        parse_line(1, "[1]")


def test_dump_load_roundtrip_keeps_cjk_and_null_route(tmp_path):
    rows = [GOOD, {**GOOD, "id": "q2", "query": "另一条", "route": None, "relevant_chunk_ids": ["c-9"]}]
    src = tmp_path / "golden.jsonl"
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n\n", encoding="utf-8")
    items = load_golden(src)
    assert [i.id for i in items] == ["q1", "q2"] and items[0].query == "年假申请流程" and items[1].route is None
    out = tmp_path / "out.jsonl"
    assert dump_golden(items, out) == 2 and load_golden(out) == items


def test_load_rejects_duplicate_ids_and_empty_file(tmp_path):
    dup = tmp_path / "dup.jsonl"
    dup.write_text(json.dumps(GOOD) + "\n" + json.dumps(GOOD) + "\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="id 重复"):
        load_golden(dup)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="为空"):
        load_golden(empty)
