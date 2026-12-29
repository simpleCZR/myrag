"""build_golden 的纯逻辑：spec 校验、合成语料的确定性与自洽。DB 解析在 tests/integration/test_build_golden_real.py。"""
import pytest

from app.core.eval import build_golden as bg
from app.core.eval.corpus import write_corpus

ITEM = {"id": "a", "query": "q", "doc": "d.txt", "anchors": ["x"], "tags": ["kw"], "route": "rag", "note": ""}
OK = {"tenant": "t", "kb": "k", "items": [ITEM]}


def test_corpus_is_deterministic_and_spec_is_self_consistent(tmp_path):
    a = write_corpus(tmp_path / "a", n_docs=12, n_noise=5)
    b = write_corpus(tmp_path / "b", n_docs=12, n_noise=5)
    fa = sorted((tmp_path / "a" / "synthetic").glob("*.txt"))
    fb = sorted((tmp_path / "b" / "synthetic").glob("*.txt"))
    assert len(fa) == 17 and [p.read_bytes() for p in fa] == [p.read_bytes() for p in fb]  # 同参数同字节
    assert (a["docs"], a["noise"], a["items"]) == (12, 5, 24)
    tenant, kb, items = bg.load_spec(a["spec"])
    assert tenant == "t-eval" and kb and len(items) == 24
    texts = {p.name: p.read_text(encoding="utf-8") for p in fa}
    facts = [it.anchors[0] for it in items]
    # 每篇 2 条 query（kw/sem）共用 1 条锚点：不同锚点 = 篇数；锚点在本文档内唯一
    assert len(set(facts)) == 12
    assert all(it.anchors == (facts[0],) for it in items if it.doc == items[0].doc)
    assert all(texts[it.doc].count(it.anchors[0]) == 1 for it in items)
    toks = {f"synctok{i:04d}" for i in range(12)}
    assert all(sum(t in text for text in texts.values()) == 1 for t in toks)  # 唯一词元全局只出现一次
    kw = [it for it in items if it.tags == ("keyword",)]
    assert len(kw) == 12 and all(it.query.split(" ")[0] in it.anchors[0] for it in kw)  # 关键词 query 带的就是本文档的词元
    sem = [it for it in items if it.tags == ("semantic",)]
    assert len({it.query for it in sem}) == 12 and not any(t in it.query for t in toks for it in sem)  # 语义 query 唯一、不带词元
    assert all(it.route == "rag" for it in items)


def test_spec_validation_rejects_bad_annotations(tmp_path):
    assert bg.parse_spec(OK)[2][0].anchors == ("x",)
    bare = dict(ITEM); bare.pop("anchors")
    assert bg.parse_spec({**OK, "items": [bare]})[2][0].anchors == ()  # 没写 anchors = 只按文档判
    bad = [
        [], {**OK, "extra": 1}, {**OK, "items": []},
        {**OK, "items": [dict(ITEM, foo=1)]}, {**OK, "items": [dict(ITEM, id="")]},
        {**OK, "items": [dict(ITEM, route="router")]}, {**OK, "items": [dict(ITEM, anchors=["x", "x"])]},
        {**OK, "items": [ITEM, ITEM]}, {**OK, "items": [dict(ITEM, anchors=["y" * (bg.ANCHOR_MAX + 1)])]},
    ]
    for data in bad:
        with pytest.raises(bg.SpecError):
            bg.parse_spec(data)
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("a: [1", encoding="utf-8")
    with pytest.raises(bg.SpecError, match="YAML"):
        bg.load_spec(bad_yaml)