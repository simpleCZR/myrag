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
        self.last_usage: dict | None = None    # 最近一次调用的 token 用量，来自最后一片 usage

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
        if kw.get("with_usage"):               # turn_end 要报用量；不请求的调用请求体保持原样
            body["stream_options"] = {"include_usage": True}
        for key in ("temperature", "max_tokens"):     # 调用方可选覆盖
            if key in kw:
                body[key] = kw[key]
        self.last_usage = None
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
                usage = chunk.get("usage")  # 带用量的那一片没有 choices
                if usage and kw.get("with_usage"):  # 没请求用量就不认，哪怕服务端照样回了
                    self.last_usage = {"prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": int(usage.get("completion_tokens") or 0)}
                    continue
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield text

    async def aclose(self) -> None:
        await self._client.aclose()


def build_chat_model(config: dict, base_url: str):
    """LangGraph 用的 LangChain 聊天模型，与 OpenAICompatibleLLM 读同一份配置（§2.5）。
    厂商类只在本目录内 import（红线 23）；工具调用由 LangGraph 侧 bind_tools 完成。
    max_retries=0：重试归降级链管，不和 SDK 的重试叠乘。"""
    from langchain_openai import ChatOpenAI

    env_name = config.get("api_key_env")
    api_key = os.environ.get(env_name) if env_name else None
    return ChatOpenAI(model=config["model"], api_key=api_key or "not-set",
                      base_url=config.get("base_url", base_url),
                      timeout=float(config.get("timeout", 60.0)), max_retries=0)
