"""工厂消费方：文本 → 向量，自动套 GPU 常驻槽位。
业务代码只认这个类，不直接碰 provider / gpu_manager 原语。"""
from __future__ import annotations

from collections.abc import Sequence

from app.core.models.factory import get_text_embedder
from app.core.rag.embedders.batch import EmbedderLike, embed_texts
from app.core.rag.gpu_manager import GPUUse, GPUManager, get_gpu_manager


class CapabilityMissingError(RuntimeError):
    def __init__(self, capability: str) -> None:
        super().__init__(f"能力缺失: {capability}")
        self.capability = capability


class TextEmbeddingService:
    def __init__(self, embedder: EmbedderLike | None, gpu: GPUManager | None = None, *,
                 batch_size: int = 64) -> None:
        self._embedder = embedder
        self._gpu = gpu
        self._batch_size = batch_size

    @classmethod
    def from_components(cls, *, batch_size: int = 64) -> "TextEmbeddingService":
        return cls(get_text_embedder(), get_gpu_manager(), batch_size=batch_size)

    @property
    def available(self) -> bool:
        """调用方据此降级；不要靠捕获异常判断缺能力。"""
        return self._embedder is not None

    @property
    def model_ver(self) -> str:
        if self._embedder is None:
            raise CapabilityMissingError("text_embedding")
        return self._embedder.model_ver

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._embedder is None:
            raise CapabilityMissingError("text_embedding")
        if self._gpu is None:
            return await embed_texts(self._embedder, texts, batch_size=self._batch_size)
        async with self._gpu.slot(GPUUse.RESIDENT):
            return await embed_texts(self._embedder, texts, batch_size=self._batch_size)
