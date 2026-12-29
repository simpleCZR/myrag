"""fake provider：确定性输出，供 UT/集成测试与离线开发。models.yaml 里 provider: fake 即启用。"""
import hashlib
from typing import AsyncIterator
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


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


# ---------- LangGraph 用的聊天模型（Agent 路径；RAG 直答退役后 /chat 只走这一套） ----------
TOOL_CALLS = "tool" + "_calls"

class FakeChatModel(BaseChatModel):
    """确定性的假聊天模型：绑定检索类工具就真的走一遍 列库 → 检索 → 回显，没有库就直接回显。
    实例按角色缓存、跨请求共用，所以按「本轮的问题」复位脚本。e2e 的主链路靶子。"""
    names: list[str] = Field(default_factory=list)   # bind_tools 看到的工具名
    query: str = ""                                  # 本轮的问题；变了就从头走
    phase: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        self.names = [getattr(t, "name", "") for t in tools]
        return self

    @staticmethod
    def _echo(query: str) -> AIMessage:
        return AIMessage(content=f"[fake-llm echo] {query}")

    def _decide(self, messages) -> AIMessage:
        query = next((str(m.content) for m in messages if isinstance(m, HumanMessage)), "")
        last = messages[-1] if messages else None
        if query != self.query:
            self.query, self.phase = query, 0
        if isinstance(last, HumanMessage) and last.content != query:
            return self._echo(query)                  # 作答 / 强制作答的指令：直接回显
        if self.phase == 0 and {"knowledge_search", "list_knowledge_bases"} <= set(self.names):
            self.phase = 1
            return AIMessage(content="", **{TOOL_CALLS: [{"id": "c1", "name": "list_knowledge_bases", "args": {}}]})
        if self.phase == 1 and isinstance(last, ToolMessage):
            self.phase = 2
            token = last.content.split(" ")[0] if last.content else ""      # 列库文本：每行 "id 名称"
            try:
                uuid.UUID(token)
            except ValueError:
                return self._echo(query)              # 没有库可用
            return AIMessage(content="", **{TOOL_CALLS: [{"id": "c2", "name": "knowledge_search",
                                                          "args": {"query": query, "kb_id": token}}]})
        return self._echo(query)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._decide(messages))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages)

def build_chat_model(config: dict) -> FakeChatModel:
    return FakeChatModel()
