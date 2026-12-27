"""真实 LLM provider（OpenAI 兼容流式）：不出网，用 httpx.MockTransport 喂假响应。"""
import json

import httpx
import pytest
import yaml

from app.core.models import factory
from app.core.models.base import LLMClient
from app.core.models.providers import bigmodel, dashscope, deepseek, ollama, openai
from app.core.models.providers._openai_compatible import OpenAICompatibleLLM

VENDORS = [
    (dashscope, "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    (deepseek, "https://api.deepseek.com/v1"),
    (openai, "https://api.openai.com/v1"),
    (bigmodel, "https://open.bigmodel.cn/api/paas/v4"),
    (ollama, "http://localhost:11434/v1"),
]


def _sse(*chunks: object) -> bytes:
    lines = [f"data: {json.dumps(c) if isinstance(c, dict) else c}\n\n" for c in chunks]
    return "".join(lines).encode()


async def _collect(llm, messages, **kw):
    return [t async for t in llm.chat_stream(messages, **kw)]


@pytest.fixture(autouse=True)
def _reset_factory():
    factory.reset_for_test()
    yield
    factory.reset_for_test()


async def test_stream_yields_only_content_deltas():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(body=json.loads(request.content),
                    auth=request.headers.get("Authorization"), url=str(request.url))
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"role": "assistant"}}]},   # 只有角色，不出字
            {"choices": [{"delta": {"content": "你"}}]},
            {"choices": [{"delta": {"content": "好"}}]},
            "not json",                                        # 坏行跳过
            "[DONE]",
            {"choices": [{"delta": {"content": "不该到"}}]},    # 结束标记之后不再出字
        ))

    llm = OpenAICompatibleLLM("https://api.example.test/v1/", "m",
                              api_key="sk-t", transport=httpx.MockTransport(handler))
    assert await _collect(llm, [{"role": "user", "content": "hi"}]) == ["你", "好"]
    assert seen["url"] == "https://api.example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-t"
    assert seen["body"] == {"model": "m", "stream": True,
                            "messages": [{"role": "user", "content": "hi"}]}


async def test_optional_kwargs_passed_only_when_given():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=_sse("[DONE]"))

    llm = OpenAICompatibleLLM("https://api.example.test/v1", "m",
                              transport=httpx.MockTransport(handler))
    await _collect(llm, [], temperature=0.3, max_tokens=64, top_p=0.9)
    await _collect(llm, [])
    assert (bodies[0]["temperature"], bodies[0]["max_tokens"]) == (0.3, 64)
    assert "top_p" not in bodies[0]            # 没约定的参数不透传
    assert "temperature" not in bodies[1] and "max_tokens" not in bodies[1]


async def test_http_error_raised_for_fallback_chain():
    """出错必须抛出来，后面的 fallback_chain 才能接住；不能吞掉后静默返回空回答。"""
    llm = OpenAICompatibleLLM("https://api.example.test/v1", "m",
                              transport=httpx.MockTransport(lambda _: httpx.Response(500, text="boom")))
    with pytest.raises(httpx.HTTPStatusError):
        await _collect(llm, [])


@pytest.mark.parametrize("mod,base", VENDORS)
def test_vendor_build(monkeypatch, mod, base):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "k")
    config = {"model": "x", "api_key_env": "DASHSCOPE_API_KEY"}
    if mod is ollama:
        config.pop("api_key_env")             # 本地 ollama 不需要密钥
    llm = mod.build(config)
    assert isinstance(llm, (OpenAICompatibleLLM, LLMClient))
    assert str(llm._client.base_url).rstrip("/") == base
    assert (llm._client.headers.get("Authorization") is None) == (mod is ollama)


def test_factory_builds_real_llm_from_yaml(monkeypatch, tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump({
        "llm": {"provider": "deepseek", "model": "deepseek-chat",
                "api_key_env": "DEEPSEEK_API_KEY"}}), encoding="utf-8")
    monkeypatch.setenv("MODELS_YAML", str(p))

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert factory.get_llm() is None            # 缺 key → 能力缺失，不启动失败（红线 18）
    assert factory.capability_report()["llm"] == "missing:env DEEPSEEK_API_KEY missing"

    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    factory.reset_for_test()                     # 上一步已把“缺 key”记入缺失名单，清掉重装
    assert isinstance(factory.get_llm(), OpenAICompatibleLLM)

async def test_usage_chunk_captured_only_when_requested():
    usage = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "好"}}]}, {"usage": usage}))

    llm = OpenAICompatibleLLM("https://api.example.test/v1", "m", api_key="sk",
                              transport=httpx.MockTransport(handler))
    assert await _collect(llm, []) == ["好"]                 # 带用量的那一片不出字
    assert bodies[0].get("stream_options") is None and llm.last_usage is None
    assert await _collect(llm, [], with_usage=True) == ["好"]
    assert bodies[1]["stream_options"] == {"include_usage": True}
    assert llm.last_usage == {"prompt_tokens": 12, "completion_tokens": 5}
