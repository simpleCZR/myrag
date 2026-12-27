"""智谱 bigmodel 的 OpenAI 兼容端点。配置：model、api_key_env。"""
from ._openai_compatible import OpenAICompatibleLLM

BASE_URL = "https://open.bigmodel.cn/api/paas/v4"


def build(config: dict) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM.from_config(config, BASE_URL)
