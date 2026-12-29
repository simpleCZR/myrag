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

def test_hard_corpus_fact_in_second_child_with_headers_and_decoys(tmp_path):
    from app.core.eval.corpus import write_hard_corpus
    from app.core.rag.chunking import TextChunker
    from app.core.rag.loaders.plain_text import blocks_from_text
    a = write_hard_corpus(tmp_path / "h", n_docs=10, noise_per_topic=2)
    files = sorted((tmp_path / "h" / "hard").glob("*.md"))
    assert (a["docs"], a["decoys"], a["noise"], a["items"], len(files)) == (10, 30, 20, 20, 60)
    tenant, kb, items = bg.load_spec(a["spec"])
    assert tenant == "t-eval" and kb and len(items) == 20
    texts = {p.name: p.read_text(encoding="utf-8") for p in files}
    toks = {f"hdtok{i:04d}" for i in range(10)}
    assert all(sum(t in tx for tx in texts.values()) == 1 for t in toks)  # 词元全局唯一
    sem = [it for it in items if "semantic" in it.tags]
    assert len({it.query for it in sem}) == 10 and not any(t in it.query for it in sem for t in toks)
    for it in items:  # 走真实 loader + chunker：标题被认出、事实句整句在第二个子块、父块含它
        parents, children = TextChunker().split(blocks_from_text(texts[it.doc], md=True))
        hit = [c for c in children if it.anchors[0] in c.content]
        assert len(hit) == 1 and hit[0].seq == 1 and hit[0].header_path, (it.id, [c.seq for c in children])
        assert it.anchors[0] in parents[hit[0].parent_seq].content
    md = {"id": "x", "query": "q", "doc": "hard_0000.md", "anchors": [items[0].anchors[0]],
          "tags": ["keyword"], "route": "rag", "note": ""}
    assert bg.parse_spec({"tenant": "t", "kb": "k", "items": [md]})[2][0].doc.endswith(".md")  # parse_spec 接受 .md
