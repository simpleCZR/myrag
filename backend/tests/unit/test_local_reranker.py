"""LocalReranker 单测：不加载真实模型，推理函数换成桩。"""
import asyncio

from app.core.models.providers import local


class _Model:
    def to(self, device):
        return self

    def eval(self):
        return self


def _reranker(monkeypatch, scores):
    r = local.LocalReranker(object(), _Model(), device="cpu")
    monkeypatch.setattr(r, "_score", lambda query, docs: list(scores))
    return r


def test_rerank_returns_every_index_sorted_desc(monkeypatch):
    r = _reranker(monkeypatch, [0.1, 0.9, 0.5])
    assert asyncio.run(r.rerank("q", ["a", "b", "c"])) == [(1, 0.9), (2, 0.5), (0, 0.1)]


def test_rerank_types_match_contract(monkeypatch):
    r = _reranker(monkeypatch, [0.2, 0.8])
    out = asyncio.run(r.rerank("q", ["a", "b"]))
    assert all(isinstance(i, int) and isinstance(s, float) for i, s in out)
    assert sorted(i for i, _ in out) == [0, 1]


def test_rerank_equal_scores_keep_original_order(monkeypatch):
    r = _reranker(monkeypatch, [0.5, 0.5, 0.5])
    assert asyncio.run(r.rerank("q", ["a", "b", "c"])) == [(0, 0.5), (1, 0.5), (2, 0.5)]


def test_rerank_empty_docs():
    r = local.LocalReranker(object(), _Model(), device="cpu")
    assert asyncio.run(r.rerank("q", [])) == []


def test_build_reranker_cpu_fallback(monkeypatch):
    monkeypatch.setattr(local, "_cuda_available", lambda: False)
    monkeypatch.setattr(local, "_load_reranker", lambda name: (object(), _Model()))
    built = local.build({"kind": "reranker", "model": "E:\\x", "device": "gpu",
                         "batch_size": 8, "max_length": 256})
    assert isinstance(built, local.LocalReranker)
    assert built.device == "cpu"
    assert built._batch == 8
    assert built._max_length == 256


def test_build_rejects_unsupported_kind():
    try:
        local.build({"kind": "vlm"})
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported kind 应抛 ValueError")
