"""fake provider：确定性输出，供 UT/集成测试与离线开发。models.yaml 里 provider: fake 即启用。"""
import hashlib
from typing import AsyncIterator


def _fake_vec(text: str, dim: int = 64) -> list[float]:
    h = hashlib.sha256(text.encode()).digest()
    return [b / 255.0 for b in (h * ((dim // len(h)) + 1))[:dim]]


def build(config):
    kind = config.get("kind", "llm")

    if kind == "llm":
        class FakeLLM:
            async def chat_stream(self, messages, **kw) -> AsyncIterator[str]:
                last = messages[-1]["content"] if messages else ""
                reply = f"[fake-llm echo] {last}"
                for i in range(0, len(reply), 8):
                    yield reply[i:i + 8]
        return FakeLLM()

    if kind == "vlm":
        class FakeVLM:
            async def caption(self, image_bytes: bytes, prompt: str) -> str:
                return f"[fake-vlm caption] {len(image_bytes)} bytes; prompt={prompt!r}"
            async def answer(self, image_bytes: bytes, question: str, prompt: str) -> str:
                return f"[fake-vlm answer] {question!r} ({len(image_bytes)} bytes)"
        return FakeVLM()

    if kind == "text_embedding":
        class FakeTextEmbedder:
            model_ver = "fake-v1"
            async def embed(self, texts):
                return [_fake_vec(t) for t in texts]
        return FakeTextEmbedder()

    if kind == "visual_embedding":
        class FakeVisualEmbedder:
            model_ver = "fake-vis-v1"
            async def embed(self, images):
                return [_fake_vec(f"img:{len(b)}") for b in images]
        return FakeVisualEmbedder()

    if kind == "loader":
        class FakeLoader:
            """Loader 接口的 fake：txt/md 按 UTF-8 解码、空行分段。
            契约与 core/rag/loaders/base.py 一致：返回 block 列表 [{type, text, page_no}]，顺序即阅读顺序。"""

            async def parse(self, data: bytes, filename: str) -> list[dict]:
                text = data.decode("utf-8", errors="replace")
                paras = [p.strip() for p in text.split("\n\n") if p.strip()]
                return [{"type": "text", "text": p, "page_no": 1 + i // 40} for i, p in enumerate(paras)]
        return FakeLoader()


    if kind == "reranker":
        class FakeReranker:
            """Reranker 接口的 fake：按词重叠打分，分数 ∈ [0,1]。"""

            async def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
                q = set(query.split())
                return sorted(((i, len(q & set(d.split())) / max(1, len(q))) for i, d in enumerate(docs)),
                            key=lambda x: -x[1])
        return FakeReranker()

    raise ValueError(f"fake provider unsupported kind: {kind}")
