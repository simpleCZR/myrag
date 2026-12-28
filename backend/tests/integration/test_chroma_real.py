"""真 Chroma 集成测试：临时目录起 embedded 实例，走一遍写、查、删。

单测里的 FakeCollection 是照接口写的，库端规则（如 $and 至少两个子表达式）它不知道；
这里用真库专门拦这一类问题。chromadb 未安装时整文件跳过。
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("chromadb")

from app.core.rag.vectorstore import ChromaVectorStore, VectorItem   # noqa: E402

VER = "fake-v1"

def _store(tmp_path) -> ChromaVectorStore:
    cfg = SimpleNamespace(mode="embedded", persist_dir=str(tmp_path / "chroma"))
    return ChromaVectorStore.from_settings(cfg, VER)

def _item(i, kb="kb1", vec=(1.0, 0.0)):
    return VectorItem(id=i, embedding=list(vec),
                      metadata={"doc_id": "d1", "kb_id": kb, "content": f"text {i}",
                                "text_offset": (0, 10), "parent_seq": None})

async def test_real_chroma_accepts_filter_and_decodes(tmp_path):
    s = _store(tmp_path)
    assert await s.upsert_many([_item("a"), _item("b", vec=(0.9, 0.1)),
                                _item("c", kb="kb2", vec=(0.0, 1.0))]) == 3
    hits = await s.search([1.0, 0.0], 5, ["kb1"])      # where 被真库接受，kb2 的没漏出来
    assert [h.id for h in hits] == ["a", "b"]
    assert all(h.score > 0 for h in hits) and hits[0].score >= hits[1].score
    top = hits[0]
    assert top.content == "text a" and top.doc_id == "d1"
    assert top.metadata["text_offset"] == (0, 10) and top.metadata["parent_seq"] is None
    assert await s.search([1.0, 0.0], 5, ["kb-none"]) == []        # 过滤无命中返回空列表
    assert await s.delete_many(["a"]) == 1
    assert [h.id for h in await s.search([1.0, 0.0], 5, ["kb1"])] == ["b"]

async def test_real_chroma_reopen_same_path_keeps_data(tmp_path):
    await _store(tmp_path).upsert_many([_item("a"), _item("c", kb="kb2", vec=(0.0, 1.0))])
    reopened = _store(tmp_path)                       # 按同一路径重新装配能拿到数据
    assert [h.id for h in await reopened.search([1.0, 0.0], 5, ["kb1"])] == ["a"]
    assert [h.id for h in await reopened.search([0.0, 1.0], 5, ["kb2"])] == ["c"]
