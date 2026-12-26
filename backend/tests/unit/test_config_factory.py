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
    factory.reset_for_test()
    rep = factory.capability_report()
    assert rep["llm"] == "ok"
    assert rep["vlm"].startswith("missing")

def test_no_provider_import_in_business_code():
    """架构守卫（红线 23）：业务代码只能经 core.models.factory 拿能力，
    任何文件都不得出现 models.providers 的引用。"""
    roots = [Path("app/core/services"), Path("app/core/rag"), Path("app/api")]
    files = [f for r in roots if r.exists() for f in r.rglob("*.py")]
    if not files:
        pytest.skip("业务目录尚未创建")
    offenders = [str(f) for f in files if "models.providers" in f.read_text(encoding="utf-8")]
    assert not offenders, f"业务代码直接引用 provider: {offenders}"
