"""批量文本向量化：provider 的 embed 放进线程或直接 await，分批、保序、严格校验。
失败一律抛 EmbeddingError，绝不静默补零向量（补零会污染检索且难以察觉）。"""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Sequence
from typing import Protocol


class EmbeddingError(RuntimeError):
    pass


class EmbedderLike(Protocol):
    """与 core.models.base.TextEmbedder 对齐；此处不 import provider 侧任何符号（红线 23）。
    embed 可以是同步实现（重调用，进线程）或 async 实现（直接 await）。"""
    model_ver: str

    def embed(self, texts: list[str]): ...  # list[list[float]] 或其 awaitable


def _check(batch: list[str], vectors, offset: int, dim: int | None) -> int:
    if len(vectors) != len(batch):
        raise EmbeddingError(f"embedding 返回数量不符: 入 {len(batch)} / 出 {len(vectors)}（第 {offset} 条起）")
    try:
        out = [[float(x) for x in v] for v in vectors]
    except (TypeError, ValueError) as e:
        raise EmbeddingError(f"embedding 含非数值分量（第 {offset} 条起）: {e}") from e
    for i, v in enumerate(out):
        if not v:
            raise EmbeddingError(f"embedding 返回空向量（第 {offset + i} 条）")
        if dim is None:
            dim = len(v)
        elif len(v) != dim:
            raise EmbeddingError(f"embedding 维度不一致: 期望 {dim}，第 {offset + i} 条为 {len(v)}")
    return dim  # type: ignore[return-value]


async def _call_embed(embedder: EmbedderLike, batch: list[str]) -> list[list[float]]:
    if inspect.iscoroutinefunction(embedder.embed):
        return await embedder.embed(batch)                    # type: ignore[no-any-return]
    return await asyncio.to_thread(embedder.embed, batch)     # type: ignore[no-any-return]

async def embed_texts(embedder: EmbedderLike, texts: Sequence[str], *, batch_size: int = 64) -> list[list[float]]:
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")
    texts = ["" if t is None else str(t) for t in texts]
    out: list[list[float]] = []
    dim: int | None = None
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        try:
            vectors = await _call_embed(embedder, batch)
        except Exception as e:                               # noqa: BLE001
            raise EmbeddingError(f"embedding 调用失败（第 {start} 条起，批大小 {len(batch)}）: "
                                 f"{type(e).__name__}: {e}") from e
        dim = _check(batch, vectors, start, dim)
        out.extend(vectors)
    return out
