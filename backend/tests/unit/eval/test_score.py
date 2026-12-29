"""score CLI：装配→加载→跑→写报告→闸，注入 fake 工厂不碰 settings/PG；退出码 0/1/2；评测集坏时不装配。"""

import json
from types import SimpleNamespace

import pytest

from app.core.eval import score
from app.core.eval.golden import GoldenItem, dump_golden
from app.core.rag.retriever import SearchHit

HITS = [SearchHit("a", 0.5, {"doc_id": "d-a"}), SearchHit("b", 0.5, {"doc_id": "d-b"})]
CAPS = {"text_embedding": "configured", "reranker": "missing:not configured"}


class Fake:
    def __init__(self):
        self.config = SimpleNamespace(final_top_k=8, vector_top_k=20, fts_top_k=20)

    async def retrieve(self, query, *, kb_ids, top_k=None, rerank=None):
        from app.core.db.engine import get_session_factory
        get_session_factory()  # CLI 不经 lifespan：跑检索时引擎必须已建，否则真 FTS 路每条都 RuntimeError
        return SimpleNamespace(hits=HITS, degraded=("vector_failed: x",), rerank_applied=False)


def golden(path, n=60, chunk="b"):
    dump_golden([GoldenItem(f"q{i}", f"问题{i}", ("kb",), (chunk,), (), "rag", ("keyword",)) for i in range(n)], path)
    return str(path)


def run(args, factory=lambda t: Fake()):
    return score.main(args, retriever_factory=factory, capability_report_fn=lambda: CAPS)


def test_pass_writes_report_with_capabilities_and_prints_table(tmp_path, capsys):
    out = tmp_path / "rep"
    code = run(["--tenant", "t-1", "--golden", golden(tmp_path / "g.jsonl"), "--out", str(out)])
    assert code == 0
    (path,) = out.glob("golden_*.json")
    assert path.read_bytes().endswith(b"\n") and not path.read_bytes().endswith(b"\r\n")
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["summary"]["recall_chunk"] == 1.0 and body["summary"]["degraded_rate"] == 1.0  # 一路挂但有结果 → 过闸但 degraded 100%
    assert body["by_tag"]["keyword"]["n"] == 60 and body["items"][0]["query"] == "问题0"
    assert body["meta"]["capabilities"] == CAPS and body["meta"]["capabilities_before"] == CAPS
    assert (body["meta"]["tenant_id"], body["meta"]["top_k"], body["meta"]["k"], body["meta"]["per_road_k"]) == ("t-1", 8, 5, [20, 20])
    text = capsys.readouterr().out
    assert "OVERALL" in text and "keyword" in text and "gate: PASS" in text and f"report: {path}" in text


def test_low_recall_fails_and_small_sample_is_inconclusive_unless_allowed(tmp_path, capsys):
    out = tmp_path / "r"
    args = ["--tenant", "t", "--golden", golden(tmp_path / "g.jsonl", chunk="zz"), "--out", str(out)]
    assert run(args) == 1
    text = capsys.readouterr().out
    assert "gate: FAIL" in text and "Recall@5 0.000 < 0.85" in text
    small = ["--tenant", "t", "--golden", golden(tmp_path / "s.jsonl", n=3), "--out", str(out)]
    assert run(small) == 2
    assert "gate: INCONCLUSIVE" in capsys.readouterr().out
    assert run(small + ["--allow-small"]) == 0  # 小样本但允许：数字仅供参考
    assert len(list(out.glob("golden_*.json"))) == 3


def test_assembly_none_bad_golden_and_missing_tenant_are_inconclusive(tmp_path, capsys):
    out = tmp_path / "r"
    assert run(["--tenant", "t", "--golden", golden(tmp_path / "g.jsonl"), "--out", str(out)], factory=lambda t: None) == 2
    assert "装配失败" in capsys.readouterr().err and not out.exists()
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "q", "query": "  ", "kb_ids": ["k"], "relevant_chunk_ids": ["c"]}\n', encoding="utf-8")
    code = run(["--tenant", "t", "--golden", str(bad)], factory=lambda t: pytest.fail("评测集坏时不该装配"))
    assert code == 2 and "第 1 行" in capsys.readouterr().err
    assert run(["--tenant", "t", "--golden", str(tmp_path / "nope.jsonl")]) == 2
    assert "读不到评测集" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run(["--golden", "x"])  # 缺 --tenant：argparse 退出 2
