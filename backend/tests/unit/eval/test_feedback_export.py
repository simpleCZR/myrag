import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from app.core.eval.build_golden import SpecError, parse_spec
from app.core.eval.feedback_export import dump_candidates, to_item


def _turn(**over):
    d = dict(id=uuid.uuid4(), question="  差旅上限？ ", route=None, degraded={"rerank_unavailable": "x"},
             citations=[{"doc_id": "d2"}, {"doc_id": "d1"}, {"doc_id": "d2"}],
             feedback={"rating": "down", "comment": "答非所问"}, created_at=datetime(2026, 12, 29, tzinfo=timezone.utc))
    d.update(over)
    return d


def test_to_item_fields():
    t = _turn(); it = to_item(**t)
    assert it["id"] == f"fb-{t['id'].hex[:8]}" and it["query"] == "差旅上限？"
    assert it["doc"] == "" and it["anchors"] == [] and it["tags"] == ["feedback"] and it["route"] == "rag"
    assert "docs=['d1', 'd2']" in it["note"] and "comment=答非所问" in it["note"] and "rerank_unavailable" in it["note"]


def test_to_item_route_enum_and_empty_citations():
    it = to_item(**_turn(route="sql", citations=None, feedback={"rating": "down"}))
    assert it["route"] == "sql" and "docs=[]" in it["note"] and "comment=" in it["note"]


def test_candidates_roundtrip(tmp_path: Path):
    items = [to_item(**_turn()), to_item(**_turn(route="rag"))]
    items[0]["doc"] = "a.txt"
    out = tmp_path / "c.yaml"
    assert dump_candidates(out, tenant="t", kb="k", items=items) == 1          # 一条 doc 为空
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert data["tenant"] == "t" and len(data["items"]) == 2
    items[1]["doc"] = "b.txt"
    dump_candidates(out, tenant="t", kb="k", items=items)
    tenant, kb, items = parse_spec(yaml.safe_load(out.read_text(encoding="utf-8")))   # 补齐 doc 后过 parse_spec
    assert (tenant, kb, len(items)) == ("t", "k", 2) and items[0].doc == "a.txt"
    with pytest.raises(SpecError):                                               # 不补 doc：被拒
        parse_spec(data)


def test_dump_writes_utf8_header(tmp_path: Path):
    out = tmp_path / "c.yaml"
    dump_candidates(out, tenant="t", kb="k", items=[])
    assert out.read_text(encoding="utf-8").startswith("# 差评候选")
