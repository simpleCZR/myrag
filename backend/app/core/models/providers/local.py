"""本地模型库（单机版）：bge-m3 文本向量。本地 reranker / VLM 后续在本文件按 kind 加分支。

约定（与 fake.py 一致）：工厂调 build(config)。
- torch、sentence-transformers 延后到调用时导入：缺依赖时抛 ImportError，
  由工厂按「能力缺失」降级（红线 18），不影响启动。
- 业务代码只走 factory.get_text_embedder()，不 import 本模块（红线 23）。
"""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

_MAX_LENGTH = 8192  # bge-m3 最长输入（token）。是上限不是补齐长度，短的句子不会变长


def _pick_device(cfg_device: str | None, cuda_available: bool) -> str:
    """device: gpu 且卡可达 → cuda，否则 cpu（gpu 不可达自动落 cpu）；显式 cpu 就 cpu。"""
    if (cfg_device or "gpu").lower() == "cpu":
        return "cpu"
    return "cuda" if cuda_available else "cpu"


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _model_name(cfg: dict) -> str:
    """yaml 里写 bge-m3 或 BAAI/bge-m3 都行；也可以写本地目录或任意 HF 仓库名。"""
    name = cfg.get("model") or "bge-m3"
    return name if "/" in name or "\\" in name else f"BAAI/{name}"


def _load_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer  # 延后导入，见模块说明
    return SentenceTransformer(model_name)


class LocalTextEmbedder:
    """同步 embed（重调用，embedders/batch.py 会自动放进线程）；线程内加锁，防并发同时打模型。"""

    def __init__(self, model, *, model_ver: str, device: str = "cpu",
                 batch_size: int = 32, normalize: bool = True) -> None:
        self._model = model
        self._device = device
        self._batch = max(1, int(batch_size))
        self._normalize = normalize
        self._lock = threading.Lock()
        self.model_ver = model_ver
        # 最长输入设在模型上。不能作为参数传给 encode：
        # sentence-transformers 6.x 对 encode 不认识的参数直接抛 ValueError
        self._model.max_seq_length = _MAX_LENGTH
        self._model.to(device)

    @property
    def device(self) -> str:
        return self._device

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            vectors = self._model.encode(
                texts, batch_size=self._batch, normalize_embeddings=self._normalize,
                convert_to_numpy=True, show_progress_bar=False)
        return [[float(x) for x in v] for v in vectors]

    def unload(self) -> None:
        """GPU 空闲卸载钩子：gpu_manager 在无占用且闲置超时后调。"""
        if self._device != "cuda":
            return
        with self._lock:
            self._model.to("cpu")
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        logger.info("bge-m3 下卡，GPU 空闲卸载")

    def reload(self) -> None:
        """重新上卡钩子：下一次占用前由游池恢复前调。"""
        if self._device != "cuda":
            return
        with self._lock:
            self._model.to("cuda")
        logger.info("bge-m3 上卡")


def _register_gpu_hooks(embedder: LocalTextEmbedder) -> None:
    """钩子只在 gpu.enabled=True 时会被 gpu_manager 触发；未启用则直通，模型常驻。"""
    from app.core.rag.gpu_manager import get_gpu_manager
    gpu = get_gpu_manager()
    gpu.add_unload_hook(embedder.unload)
    gpu.add_reload_hook(embedder.reload)


def build(config):
    kind = config.get("kind", "text_embedding")
    if kind != "text_embedding":
        raise ValueError(f"local provider unsupported kind: {kind}")
    device = _pick_device(config.get("device"), _cuda_available())
    logger.info("加载本地向量模型 %s，device=%s", _model_name(config), device)
    embedder = LocalTextEmbedder(
        _load_transformer(_model_name(config)),
        model_ver=config.get("model_ver") or "local-v1", device=device,
        batch_size=int(config.get("batch_size") or 32),
        normalize=bool(config.get("normalize", True)))
    if device == "cuda":
        _register_gpu_hooks(embedder)
    return embedder
