"""deepseek 的 OpenAI 兼容端点。配置：model、api_key_env。"""
from ._openai_compatible import OpenAICompatibleLLM

BASE_URL = "https://api.deepseek.com/v1"


def build(config: dict) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM.from_config(config, BASE_URL)
