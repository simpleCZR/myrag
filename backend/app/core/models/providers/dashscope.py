"""dashscope（阿里云百炼）的 OpenAI 兼容端点。配置：model、api_key_env。"""
from ._openai_compatible import OpenAICompatibleLLM

BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def build(config: dict) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM.from_config(config, BASE_URL)

from ._openai_compatible import build_chat_model as _build_chat_model

def build_chat_model(config: dict):
    return _build_chat_model(config, BASE_URL)
