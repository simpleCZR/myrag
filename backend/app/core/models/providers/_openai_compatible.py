"""OpenAI 兼容的 Chat Completions 流式客户端，dashscope / deepseek / openai / bigmodel / ollama 共用。
只实现 LLMClient.chat_stream；网络和 HTTP 错误原样抛出（httpx 异常），交给调用方的降级链处理。"""
from __future__ import annotations

import json
import os
from typing import AsyncIterator

import httpx


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 60.0, transport: httpx.AsyncBaseTransport | None = None):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, transport=transport,
            timeout=httpx.Timeout(timeout, connect=10.0))

    @classmethod
    def from_config(cls, config: dict, base_url: str) -> OpenAICompatibleLLM:
        env_name = config.get("api_key_env")
        return cls(base_url=config.get("base_url", base_url), model=config["model"],
                   api_key=os.environ.get(env_name) if env_name else None,
                   timeout=float(config.get("timeout", 60.0)))

    async def chat_stream(self, messages: list[dict], **kw) -> AsyncIterator[str]:
        body: dict = {"model": self.model, "messages": messages, "stream": True}
        for key in ("temperature", "max_tokens"):     # 调用方可选覆盖
            if key in kw:
                body[key] = kw[key]
        async with self._client.stream("POST", "/chat/completions", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue                      # 坏行跳过，不让一个坏包断掉整段回答
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield text

    async def aclose(self) -> None:
        await self._client.aclose()
