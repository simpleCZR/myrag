import os
import pytest

from app.core.config.settings import get_settings
from app.core.config.yaml_loader import load_profile
from app.core.models import factory
from pathlib import Path
from app.core.config.settings import _check_jwt_secret

@pytest.mark.parametrize("secret", ["", "   ", "change-me"])
@pytest.mark.parametrize("profile", ["single_laptop", "dev"])
def test_jwt_insecure_secret_rejected(secret, profile):
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        _check_jwt_secret(secret, profile)


def test_jwt_real_secret_passes():
    _check_jwt_secret("hM8q2VtP7zXw4nR6cY1uJ0eA5oS3bK9dL2fGx", "single_laptop")


def test_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("CONFIG_ENV_database__url", "postgresql+asyncpg://x:x@h:1/db")
    data = load_profile()
    assert data["database"]["url"] == "postgresql+asyncpg://x:x@h:1/db"


def test_profile_single_laptop():
    s = get_settings()
    assert s.profile == "single_laptop"
    assert s.gpu.semaphore_limit == 1          # §3.4.7
    assert s.runtime.worker_replicas == 1


def test_factory_fake_llm():
    factory.reset_for_test()
    llm = factory.get_llm()
    assert llm is not None                     # fake 底座已配置


def test_factory_missing_capability_is_none(monkeypatch):
    factory.reset_for_test()
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    assert factory.get_vlm() is None           # 未配→None→降级矩阵接管（红线 18）


def test_capability_report(monkeypatch):
    """报告不实例化：配置齐全报 configured，装配后才报 ok；缺密钥不实例化也能报出来。"""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    factory.reset_for_test()

    rep = factory.capability_report()
    assert rep["llm"] == "configured"
    assert rep["vlm"].startswith("missing")

    assert factory.get_llm() is not None
    assert factory.capability_report()["llm"] == "ok"


def test_no_provider_import_in_business_code():
    """架构守卫（红线 23）：业务代码只能经 core.models.factory 拿能力，
    任何文件都不得出现 models.providers 的引用。"""
    roots = [Path("app/core/services"), Path("app/core/rag"), Path("app/api"), Path("app/core/agent"), Path("app/core/mcp"), Path("app/core/eval")]
    files = [f for r in roots if r.exists() for f in r.rglob("*.py")]
    if not files:
        pytest.skip("业务目录尚未创建")
    offenders = [str(f) for f in files if "models.providers" in f.read_text(encoding="utf-8")]
    assert not offenders, f"业务代码直接引用 provider: {offenders}"

def test_unknown_provider_degrades_instead_of_raising(monkeypatch, tmp_path):
    """models.yaml 配了未实现的 provider：get() 返回 None，不抛异常（红线 18）。"""
    import yaml
    from app.core.models import factory

    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump({
        "llm": {"provider": "does_not_exist", "model": "x"},
        "parser": {"provider": "fake", "kind": "loader"},
    }), encoding="utf-8")
    monkeypatch.setenv("MODELS_YAML", str(p))
    factory.reset_for_test()

    assert factory.get_llm() is None
    assert factory.get_loader() is not None
    rep = factory.capability_report()
    assert rep["llm"].startswith("missing:build failed")
    assert factory.get("llm") is None  # 缓存了缺失，不会重复尝试装配


def test_agent_model_roles_match_factory():
    # AgentConfig roles are Literal-tied to factory.LLM_ROLES: a new factory role without a config counterpart goes red here
    from typing import get_args
    from app.core.config.settings import AgentConfig
    from app.core.models.factory import LLM_ROLES
    a = AgentConfig()
    assert a.decision_model == "light" and a.answer_model == "strong"
    for name in ("decision_model", "answer_model"):
        assert set(get_args(AgentConfig.model_fields[name].annotation)) == set(LLM_ROLES)


def test_agent_recursion_limit_formula():
    # 3.5.3: 3*max_steps + 6 -> 21 by default
    from app.core.config.settings import AgentConfig
    assert AgentConfig().recursion_limit == 21
    assert AgentConfig(max_steps=4).recursion_limit == 18


def test_text2sql_defaults_degrade():
    """1-8 未配即降级（红线 18）：默认不启用、没有业务库；护栏阈值有界。"""
    from app.core.config.settings import DatabaseConfig, Text2SqlConfig
    assert DatabaseConfig().business_dsns == {}
    t = Text2SqlConfig()
    assert t.enabled is False and t.llm_role == "light"
    assert 100 <= t.statement_timeout_ms <= 30_000 and 1 <= t.max_rows <= 1000


def test_text2sql_bounds_validated():
    from app.core.config.settings import Text2SqlConfig
    with pytest.raises(ValueError):
        Text2SqlConfig(statement_timeout_ms=0)
    with pytest.raises(ValueError):
        Text2SqlConfig(max_rows=5000)


def test_business_dsns_from_env(monkeypatch):
    """D21a：别名 → DSN 经配置链给出；__ 路径要能落到嵌套 dict 的键上。"""
    monkeypatch.setenv("CONFIG_ENV_database__business_dsns__erp", "postgresql+asyncpg://u:p@h:5432/erp")
    data = load_profile()
    assert data["database"]["business_dsns"]["erp"] == "postgresql+asyncpg://u:p@h:5432/erp"
