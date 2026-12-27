"""本地文本向量（bge-m3）provider 的单元测试：不装 torch、不下模型，模型对象注入假的。"""
import math

import pytest

from app.core.models import factory
from app.core.models.providers import local

class FakeModel:
    """模拟 SentenceTransformer：只认 to() / encode()；encode 返回未归一、按长度区分的向量。"""

    def __init__(self) -> None:
        self.device: str | None = None
        self.calls: list[dict] = []

    def to(self, device):
        self.device = device

    def encode(self, texts, **kw):
        self.calls.append(kw)
        raw = [[float(len(t)), 1.0, 0.0, 0.0] for t in texts]
        if kw.get("normalize_embeddings"):              # 模拟真实模型：按参数归一
            return [[x / math.sqrt(sum(y * y for y in v)) for x in v] for v in raw]
        return raw

@pytest.fixture(autouse=True)
def _reset_factory():
    """工厂有进程级缓存；本文件的用例前后都清，避免污染其他测试。"""
    factory.reset_for_test()
    yield
    factory.reset_for_test()


def test_embed_normalizes_and_keeps_order():
    model = FakeModel()
    emb = local.LocalTextEmbedder(model, model_ver="bge-m3-v1", device="cpu")
    vectors = emb.embed(["a", "bbb", ""])
    assert len(vectors) == 3 and all(len(v) == 4 for v in vectors)
    for v in vectors:
        assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, abs_tol=1e-6)
    assert vectors[1][0] > vectors[0][0] > vectors[2][0] == 0.0        # 保序，长的排前面
    assert model.calls[0]["normalize_embeddings"] is True
    assert "max_length" not in model.calls[0]            # encode 不收这个参数
    assert model.max_seq_length == local._MAX_LENGTH      # 改为设在模型上
    assert emb.embed([]) == [] and len(model.calls) == 1              # 空输入不打模型


def test_normalize_off_keeps_raw_vector():
    emb = local.LocalTextEmbedder(FakeModel(), model_ver="v", device="cpu", normalize=False)
    assert emb.embed(["ab"]) == [[2.0, 1.0, 0.0, 0.0]]


def test_unload_moves_to_cpu_and_reload_moves_back():
    model = FakeModel()
    emb = local.LocalTextEmbedder(model, model_ver="v", device="cuda")
    emb.unload()
    assert model.device == "cpu"
    emb.reload()
    assert model.device == "cuda"


def test_cpu_instance_ignores_gpu_hooks():
    model = FakeModel()
    emb = local.LocalTextEmbedder(model, model_ver="v", device="cpu")
    emb.unload()
    emb.reload()
    assert model.device == "cpu"          # 构造时 to("cpu")，钩子没再动它


def test_build_reads_yaml_and_falls_back_to_cpu(monkeypatch):
    names: list[str] = []
    monkeypatch.setattr(local, "_load_transformer", lambda n: (names.append(n), FakeModel())[1])
    monkeypatch.setattr(local, "_cuda_available", lambda: False)
    emb = local.build({"kind": "text_embedding", "model": "bge-m3", "model_ver": "bge-m3-v1", "device": "gpu"})
    assert names == ["BAAI/bge-m3"] and emb.device == "cpu" and emb.model_ver == "bge-m3-v1"


def test_hooks_registered_on_gpu_manager(monkeypatch):
    from app.core.rag import gpu_manager

    class Recorder:
        unload = reload = None

        def add_unload_hook(self, hook): self.unload = hook
        def add_reload_hook(self, hook): self.reload = hook

    rec = Recorder()
    monkeypatch.setattr(gpu_manager, "get_gpu_manager", lambda: rec)
    model = FakeModel()
    local._register_gpu_hooks(local.LocalTextEmbedder(model, model_ver="v", device="cuda"))
    rec.unload()
    assert model.device == "cpu"
    rec.reload()
    assert model.device == "cuda"


@pytest.mark.parametrize("cfg_device, cuda, want", [
    ("gpu", True, "cuda"), ("gpu", False, "cpu"),
    ("cpu", True, "cpu"), (None, True, "cuda"),
])
def test_pick_device(cfg_device, cuda, want):
    assert local._pick_device(cfg_device, cuda) == want


def test_factory_degrades_when_local_dependency_missing(tmp_path, monkeypatch):
    yaml_path = tmp_path / "models.yaml"
    yaml_path.write_text(
        "text_embedding:\n  provider: local\n  kind: text_embedding\n"
        "  model: bge-m3\n  model_ver: bge-m3-v1\n", encoding="utf-8")
    monkeypatch.setenv("MODELS_YAML", str(yaml_path))

    def _missing(name):
        raise ImportError("No module named 'sentence_transformers'")
    monkeypatch.setattr(local, "_load_transformer", _missing)

    assert factory.get_text_embedder() is None                        # 不抛，按能力缺失
    assert "build failed" in factory.capability_report()["text_embedding"]
