from __future__ import annotations

from typing import AsyncIterator, Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    async def chat_stream(self, messages: list[dict], **kw) -> AsyncIterator[str]: ...


@runtime_checkable
class VLMClient(Protocol):
    async def caption(self, image_bytes: bytes, prompt: str) -> str: ...
    async def answer(self, image_bytes: bytes, question: str, prompt: str) -> str: ...


@runtime_checkable
class TextEmbedder(Protocol):
    model_ver: str
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class VisualEmbedder(Protocol):
    model_ver: str
    async def embed(self, images: list[bytes]) -> list[list[float]]: ...


@runtime_checkable
class Reranker(Protocol):
    async def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]: ...


@runtime_checkable
class OCREngine(Protocol):
    async def recognize(self, image_bytes: bytes) -> str: ...


@runtime_checkable
class Loader(Protocol):
    """与 core/rag/loaders/base.py 的 Loader 同一契约：原件字节 + 文件名 → block 列表。"""

    async def parse(self, data: bytes, filename: str) -> list[dict]: ...
