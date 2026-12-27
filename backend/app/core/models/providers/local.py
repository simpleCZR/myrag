"""本地模型库（单机版）：bge-m3 文本向量、bge-reranker-v2-m3 重排。本地 VLM 后续在本文件按 kind 加分支。

约定（与 fake.py 一致）：工厂调 build(config)。
- torch、sentence-transformers、transformers 延后到调用时导入：缺依赖时抛 ImportError，
  由工厂按「能力缺失」降级（红线 18），不影响启动。
- 业务代码只走 factory.get_text_embedder() / get_reranker()，不 import 本模块（红线 23）。
"""
from __future__ import annotations

import asyncio
import logging
import threading

logger = logging.getLogger(__name__)

_MAX_LENGTH = 8192 # bge-m3 最长输入（token）。是上限不是补齐长度，短的句子不会变长
_MAX_PAIR_LENGTH = 512  # 重排每对 (query, doc) 截到 512 token：交叉编码器开销随长度平方涨，官方推荐值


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


def _load_reranker(model_name: str):
    """返回 (tokenizer, model)。不引入 FlagEmbedding：bge-reranker 是普通的序列分类模型，transformers 直接能推。"""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # 延后导入，见模块说明
    return AutoTokenizer.from_pretrained(model_name), AutoModelForSequenceClassification.from_pretrained(model_name)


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


class LocalReranker:
    """async rerank（rerank.py 直接 await，没有 batch.py 那样的同步异步双路判断）；推理是同步的，放进线程。"""

    def __init__(self, tokenizer, model, *, device: str = "cpu", batch_size: int = 32,
                 max_length: int = _MAX_PAIR_LENGTH) -> None:
        self._tok = tokenizer
        self._model = model
        self._device = device
        self._batch = max(1, int(batch_size))
        self._max_length = int(max_length)
        self._lock = threading.Lock()
        self._model.to(device)
        self._model.eval()

    @property
    def device(self) -> str:
        return self._device

    async def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
        """每个候选都返回，按分数降序。rerank.py 用返回的分数覆盖原分数，漏掉的候选会带着旧分数混在新分数里排。"""
        if not docs:
            return []
        texts = ["" if d is None else str(d) for d in docs]
        scores = await asyncio.to_thread(self._score, str(query), texts)
        order = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in order]

    def _score(self, query: str, docs: list[str]) -> list[float]:
        """交叉编码器：对每个 (query, doc) 对输出一个相关度，sigmoid 后是 0 到 1 的分数。"""
        import torch  # 延后导入，见模块说明

        out: list[float] = []
        with self._lock:
            for start in range(0, len(docs), self._batch):
                chunk = docs[start:start + self._batch]
                # truncation="only_second"：只截文档，不截问题
                enc = self._tok([query] * len(chunk), chunk, padding=True,
                                truncation="only_second", max_length=self._max_length,
                                return_tensors="pt").to(self._model.device)
                with torch.inference_mode():
                    logits = self._model(**enc).logits
                out.extend(float(s) for s in torch.sigmoid(logits).view(-1).tolist())
        return out

    def unload(self) -> None:
        """GPU 空闲卸载钩子。输入张量的设备取自 self._model.device，所以下卡后照常能算，只是慢。"""
        if self._device != "cuda":
            return
        with self._lock:
            self._model.to("cpu")
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        logger.info("bge-reranker 下卡，GPU 空闲卸载")

    def reload(self) -> None:
        """重新上卡钩子。"""
        if self._device != "cuda":
            return
        with self._lock:
            self._model.to("cuda")
        logger.info("bge-reranker 上卡")


def _register_gpu_hooks(provider) -> None:
    """钩子只在 gpu.enabled=True 时会被 gpu_manager 触发；未启用则直通，模型常驻。"""
    from app.core.rag.gpu_manager import get_gpu_manager
    gpu = get_gpu_manager()
    gpu.add_unload_hook(provider.unload)
    gpu.add_reload_hook(provider.reload)


def build(config):
    kind = config.get("kind", "text_embedding")
    if kind == "reranker":
        device = _pick_device(config.get("device"), _cuda_available())
        logger.info("加载本地重排模型 %s，device=%s", _model_name(config), device)
        tokenizer, model = _load_reranker(_model_name(config))
        built = LocalReranker(tokenizer, model, device=device,
                              batch_size=int(config.get("batch_size") or 32),
                              max_length=int(config.get("max_length") or _MAX_PAIR_LENGTH))
    elif kind == "text_embedding":
        device = _pick_device(config.get("device"), _cuda_available())
        logger.info("加载本地向量模型 %s，device=%s", _model_name(config), device)
        built = LocalTextEmbedder(
            _load_transformer(_model_name(config)),
            model_ver=config.get("model_ver") or "local-v1", device=device,
            batch_size=int(config.get("batch_size") or 32),
            normalize=bool(config.get("normalize", True)))
    else:
        raise ValueError(f"local provider unsupported kind: {kind}")
    if device == "cuda":
        _register_gpu_hooks(built)
    return built
