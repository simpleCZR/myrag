import logging
import pytest

from app.core.db import set_tenant
from app.core.mcp import builtin as b
from app.core.mcp import tool_registry as tr
from app.core.rag.retriever.base import SearchHit
from app.core.rag.retriever.hybrid import RetrievalResult, RetrievalUnavailable

NAMES = ["knowledge_search", "list_knowledge_bases", "ask_user"]
UNAVAILABLE = "\u4e0d\u53ef\u7528"          # the "unavailable" word in the Chinese tool messages
NO_TENANT = "\u79df\u6237"                   # "tenant"


async def _true(kb_id, tenant_id):
    return True


def _register():
    tr.reset_for_test()
    set_tenant("tenant-a")
    expected = NAMES + (["table_query"] if b.get_settings().text2sql.enabled else [])   # 登记表随 profile：开关开着多一件
    assert b.register_builtin_tools() == expected
    assert b.register_builtin_tools() == expected          # idempotent: second call adds nothing
    return expected


def _fake_retriever(monkeypatch, result=None, exc=None, none=False):
    calls = []

    class R:
        async def retrieve(self, query, *, kb_ids, top_k=None, rerank=None):
            calls.append((query, list(kb_ids), top_k))
            if exc is not None:
                raise exc
            return result

    monkeypatch.setattr("app.core.rag.assembly.build_retriever", (lambda tenant: None) if none else (lambda tenant: R()))
    return calls


def test_builtin_tools_are_registered_once_and_read_only():
    expected = _register()
    assert all(tr.is_write(n) is False for n in NAMES)
    assert [t.name for t in tr.tools_for("anyone", {})] == expected    # no acl gate -> every role sees them


async def test_ask_user_raises_signal():
    _register()
    with pytest.raises(b.AskUserRequested) as e:
        await b.ask_user(question="Which quarter?")
    assert e.value.question == "Which quarter?"


async def test_knowledge_search_rejects_invisible_kb(monkeypatch):
    _register()
    seen = []

    async def fake_visible(kb_id, tenant_id):
        seen.append((kb_id, tenant_id))
        return False

    monkeypatch.setattr(b, "kb_visible", fake_visible)
    out = await b.knowledge_search("q", "kb-not-mine")
    assert seen == [("kb-not-mine", "tenant-a")]
    assert "kb-not-mine" in out and "list_knowledge_bases" in out


async def test_knowledge_search_formats_hits_and_degraded(monkeypatch):
    _register()
    monkeypatch.setattr(b, "kb_visible", _true)
    hit = SearchHit("c1", 0.9, {"doc_id": "d1", "content": "x" * 1000, "header_path": "1 Overview", "page_start": 3})
    result = RetrievalResult("q", [hit], ("vector_disabled: no embedder",), False, None)
    calls = _fake_retriever(monkeypatch, result=result)
    out = await b.knowledge_search("q", "kb-1", top_k=7)
    assert calls == [("q", ["kb-1"], 7)]
    assert out.startswith("[1] doc_id=d1 chunk_id=c1 page=3 section=1 Overview\n")
    expected = ("1 Overview\n" + "x" * 1000)[:b.SNIPPET_CHARS]      # hit_text = header + content, capped as a whole
    assert out == "[1] doc_id=d1 chunk_id=c1 page=3 section=1 Overview\n" + expected + "\n\ndegraded: vector_disabled: no embedder"
    assert "degraded: vector_disabled" in out


async def test_knowledge_search_maps_failures_to_text(monkeypatch):
    _register()
    monkeypatch.setattr(b, "kb_visible", _true)
    _fake_retriever(monkeypatch, none=True)
    assert UNAVAILABLE in (await b.knowledge_search("q", "kb-1"))                  # retriever not built
    _fake_retriever(monkeypatch, exc=RetrievalUnavailable("both roads down"))
    assert UNAVAILABLE in (await b.knowledge_search("q", "kb-1"))                  # both roads failed
    _fake_retriever(monkeypatch, result=RetrievalResult("q", [], (), False, None))
    out = await b.knowledge_search("q", "kb-1")
    assert "[1]" not in out                                                        # empty: no numbered hit


async def test_both_roads_failed_is_logged_and_text_unchanged(monkeypatch, caplog):
    _register()
    monkeypatch.setattr(b, "kb_visible", _true)
    _fake_retriever(monkeypatch, exc=RetrievalUnavailable("both roads down"))
    with caplog.at_level(logging.WARNING, logger="app.core.mcp.builtin"):
        out = await b.knowledge_search("q", "kb-1")
    assert UNAVAILABLE in out  # 给模型的文案不变
    recs = [r for r in caplog.records if "两路皆败" in r.getMessage()]
    assert len(recs) == 1 and recs[0].levelname == "WARNING", caplog.text
    msg = recs[0].getMessage()
    assert "query='q' kb_id=kb-1: both roads down" in msg, msg  # query / kb_id / 原因都在


async def test_retriever_not_built_is_not_logged_as_both_roads_failed(monkeypatch, caplog):
    _register()
    monkeypatch.setattr(b, "kb_visible", _true)
    _fake_retriever(monkeypatch, none=True)
    with caplog.at_level(logging.WARNING, logger="app.core.mcp.builtin"):
        assert UNAVAILABLE in (await b.knowledge_search("q", "kb-1"))
    assert not [r for r in caplog.records if "两路皆败" in r.getMessage()]  # 未装配不是两路皆败


async def test_missing_tenant_context_is_reported_not_raised(monkeypatch):
    _register()

    def boom():
        raise RuntimeError("no tenant")

    monkeypatch.setattr(b, "current_tenant", boom)
    out = await b.knowledge_search("q", "kb-1")
    assert NO_TENANT in out and "kb-1" not in out      # mentions the tenant context; never reached the kb check
    assert NO_TENANT in (await b.list_knowledge_bases())                    # same rule for the other tool


def test_create_app_registers_builtin_tools():
    from app.main import create_app                      # app factory = wiring, like routers
    tr.reset_for_test()
    create_app()
    assert set(NAMES) <= set(tr.names())
