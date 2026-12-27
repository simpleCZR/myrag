"""本地 ollama 的 OpenAI 兼容端点。配置：model；不需要 api_key_env。"""
from ._openai_compatible import OpenAICompatibleLLM

BASE_URL = "http://localhost:11434/v1"


def build(config: dict) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM.from_config(config, BASE_URL)
