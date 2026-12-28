"""llm 角色分级（v5.0 §2.5）：只配 light 时 strong 与它共用同一实例；
平铺写法保持旧行为；get_chat_model 与 get_llm 读同一份配置。"""

import pytest
import yaml

from app.core.models import factory

KEY = "TEST_ROLES_LLM_KEY"


def _write(monkeypatch, tmp_path, llm_section: dict) -> None:
    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump({"llm": llm_section}), encoding="utf-8")
    monkeypatch.setenv("MODELS_YAML", str(p))
    factory.reset_for_test()


@pytest.fixture(autouse=True)
def _reset():
    yield
    factory.reset_for_test()


def test_strong_falls_back_to_light_and_shares_instance(monkeypatch, tmp_path):
    monkeypatch.setenv(KEY, "k")
    _write(monkeypatch, tmp_path, {"light": {"provider": "bigmodel", "model": "m", "api_key_env": KEY}})

    light = factory.get_llm("light")
    assert light is not None
    assert light is factory.get_llm("strong")     # 没配 strong：共用，不各建一个连接
    assert light is factory.get_llm()             # 不带角色 = strong
    assert light is factory.get("llm", "strong")
    assert light.model == "m"

    rep = factory.capability_report()
    assert rep["llm"] == "ok"
    assert rep["llm.light"] == "ok"


def test_chat_model_shares_role_slot(monkeypatch, tmp_path):
    monkeypatch.setenv(KEY, "k")
    _write(monkeypatch, tmp_path, {"light": {"provider": "bigmodel", "model": "m", "api_key_env": KEY}})

    model = factory.get_chat_model("strong")
    assert model is not None
    assert hasattr(model, "bind_tools")          # 是 LangChain 聊天模型
    assert model is factory.get_chat_model("light")
    assert getattr(model, "model_name", getattr(model, "model", None)) == "m"


def test_both_roles_configured_are_independent(monkeypatch, tmp_path):
    monkeypatch.setenv(KEY, "k")
    monkeypatch.setenv("TEST_ROLES_LLM_KEY_2", "k2")
    _write(monkeypatch, tmp_path, {
        "light": {"provider": "bigmodel", "model": "small", "api_key_env": KEY},
        "strong": {"provider": "bigmodel", "model": "big", "api_key_env": "TEST_ROLES_LLM_KEY_2"},
    })

    light, strong = factory.get_llm("light"), factory.get_llm("strong")
    assert light is not strong
    assert (light.model, strong.model) == ("small", "big")
    assert strong is factory.get_llm()


def test_flat_layout_keeps_old_behaviour(monkeypatch, tmp_path):
    """平铺写法：两个角色都指向它，报告只有 llm 一个键（兼容现有测试与配置）。"""
    _write(monkeypatch, tmp_path, {"provider": "fake", "kind": "llm"})
    assert factory.get_llm() is factory.get_llm("light")
    assert factory.get_llm() is not None
    assert "llm.light" not in factory.capability_report()


def test_missing_key_is_none_and_reported(monkeypatch, tmp_path):
    monkeypatch.delenv(KEY, raising=False)
    _write(monkeypatch, tmp_path, {"light": {"provider": "bigmodel", "model": "m", "api_key_env": KEY}})

    assert factory.get_llm("light") is None
    assert factory.get_llm() is None             # strong 回退到 light，同样缺失
    assert factory.get_chat_model() is None
    rep = factory.capability_report()
    assert rep["llm"] == f"missing:env {KEY} missing"
    assert rep["llm.light"] == rep["llm"]


def test_invalid_role_rejected(monkeypatch, tmp_path):
    _write(monkeypatch, tmp_path, {"provider": "fake", "kind": "llm"})
    with pytest.raises(ValueError, match="unknown llm role"):
        factory.get_llm("medium")
