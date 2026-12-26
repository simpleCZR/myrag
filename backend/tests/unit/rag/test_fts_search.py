"""PGFtsSearch UT：假 scope 捕获 SQL/参数，不连库。锁行为（过滤/传参/映射/分词/异常传播），不锁表结构。"""
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.core.rag.retriever.fts import PGFtsSearch
from app.core.rag.vectorstore.base import SearchHit


class FakeSession:
    def __init__(self, rows=(), error=None):
        self.rows, self.error, self.calls = list(rows), error, []

    async def execute(self, stmt, params):
        self.calls.append((str(stmt), dict(params)))
        if self.error:
            raise self.error
        return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: list(self.rows)))


def scope(rows=(), error=None):
    session = FakeSession(rows, error)

    @asynccontextmanager
    async def _scope():
        yield session

    return _scope, session


ROW = {"chunk_id": "c1", "doc_id": "d1", "kb_id": "kb1", "content": "正文", "score": 0.42}


async def test_fts_search_sends_query_kb_and_k():
    sf, s = scope([ROW])
    hits = await PGFtsSearch(sf, lang_config="simple", segmenter=False).search("how to", 5, ["kb1", "kb1", "kb2"])
    assert hits == [SearchHit("c1", 0.42, {"doc_id": "d1", "kb_id": "kb1", "content": "正文"})]
    sql, params = s.calls[0]
    assert "c.tsv @@" in sql and "websearch_to_tsquery('simple'" in sql           # 不分词 → websearch
    assert "d.kb_id = ANY(:kb)" in sql and "JOIN documents" in sql and "LIMIT :k" in sql
    assert params == {"q": "how to", "kb": ["kb1", "kb2"], "k": 5}                 # kb 去重、按原序


async def test_fts_search_segments_and_or_joins_query():
    sf, s = scope()
    await PGFtsSearch(sf, lang_config="simple", segmenter=lambda q: q.split("|")).search("如何|配置|O'Reilly", 3, ["kb1"])
    sql, params = s.calls[0]
    assert "to_tsquery('simple'" in sql
    assert params["q"] == "'如何' | '配置' | 'O''Reilly'"                            # OR 连接、引号转义


async def test_fts_search_no_valid_token_skips_db():
    sf, s = scope()
    assert await PGFtsSearch(sf, lang_config="simple", segmenter=lambda q: []).search("？？？", 3, ["kb1"]) == []
    assert s.calls == []


async def test_fts_search_empty_query_skips_db():
    sf, s = scope()
    assert await PGFtsSearch(sf, lang_config="simple", segmenter=False).search("   ", 3, ["kb1"]) == [] and s.calls == []


async def test_fts_search_requires_kb_ids():
    sf, s = scope()
    with pytest.raises(ValueError):
        await PGFtsSearch(sf, lang_config="simple", segmenter=False).search("q", 3, [])
    assert s.calls == []


async def test_fts_search_db_error_propagates():
    sf, _ = scope(error=RuntimeError("pg down"))
    with pytest.raises(RuntimeError, match="pg down"):                              # 不吞：让 _road 记成 fts_failed
        await PGFtsSearch(sf, lang_config="simple", segmenter=False).search("q", 3, ["kb1"])
