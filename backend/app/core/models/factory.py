"""模型底座工厂：models.yaml 装配单例；缺配置=能力缺失（记 degraded，不启动失败）。
红线 23：业务代码不得 import providers 具体类，一律走 get_xxx()。"""
from __future__ import annotations

import importlib
import os
from functools import lru_cache
from typing import Any, TYPE_CHECKING
from pathlib import Path
import yaml

if TYPE_CHECKING:
    from .base import LLMClient, VLMClient, TextEmbedder, VisualEmbedder, Reranker, OCREngine, Loader


CAPABILITY_PROVIDERS = {
    "llm": ("llm", "LLMClient"),
    "vlm": ("vlm", "VLMClient"),
    "text_embedding": ("text_embedding", "TextEmbedder"),
    "visual_embedding": ("visual_embedding", "VisualEmbedder"),
    "reranker": ("reranker", "Reranker"),
    "ocr": ("ocr", "OCREngine"),
    "parser": ("parser", "Loader"),
}

@lru_cache(maxsize=1)
def _registry() -> dict[str, Any]:
    return {"instances": {}, "missing": {}, "config": _load_models_yaml()}


def _env_key(cfg: dict) -> str | None:
    env_name = cfg.get("api_key_env")
    return os.environ.get(env_name) if env_name else None


def _build(capability: str, cfg: dict[str, Any]):
    """按 provider 名装载 providers/<provider>_<cap_kind> 模块并实例化。
    约定：providers/ 目录下一 provider 一文件，模块导出 build(config) 工厂函数。"""
    provider = cfg["provider"]
    mod_name = f"app.core.models.providers.{provider}"
    mod = importlib.import_module(mod_name)
    return mod.build(cfg)

# ---- 替换 _load_models_yaml ----
def _load_models_yaml() -> dict[str, Any]:
    path = os.environ.get("MODELS_YAML", Path(__file__).resolve().parents[3] / "configs" / "models.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f.read() or "{}") or {}


# ---- 替换 get() ----
def get(capability: str):
    """获取能力实例；未配置/缺 key/装配失败 → 返回 None（调用方按降级矩阵处理，红线 18）。"""
    reg = _registry()
    if capability in reg["instances"]:
        return reg["instances"][capability]
    if capability in reg["missing"]:
        return None
    if capability not in CAPABILITY_PROVIDERS:
        raise KeyError(f"unknown capability: {capability}")
    cfg = reg["config"].get(capability) or {}
    if not cfg.get("provider"):
        reg["missing"][capability] = "not configured"
        return None
    if cfg.get("api_key_env") and not _env_key(cfg):
        reg["missing"][capability] = f"env {cfg['api_key_env']} missing"
        return None
    try:
        inst = _build(capability, cfg)
    except Exception as e:  # noqa: BLE001 —— 配置/实现问题按能力缺失降级，不让启动失败
        reg["missing"][capability] = f"build failed: {type(e).__name__}: {e}"
        return None
    reg["instances"][capability] = inst
    return inst


def _missing_reason(cfg: dict[str, Any]) -> str | None:
    """不实例化，只看配置是否具备装配条件。"""
    if not cfg.get("provider"):
        return "not configured"
    if cfg.get("api_key_env") and not _env_key(cfg):
        return f"env {cfg['api_key_env']} missing"
    return None

def capability_report() -> dict[str, str]:
    """启动自检/看板用：{capability: ok | configured | missing:原因}。
    只读配置，不实例化（懒加载，§3.4.7）。"""
    reg = _registry()
    rep = {}
    for cap in CAPABILITY_PROVIDERS:
        if cap in reg["instances"]:
            rep[cap] = "ok"
        elif cap in reg["missing"]:
            rep[cap] = f"missing:{reg['missing'][cap]}"
        else:
            reason = _missing_reason(reg["config"].get(cap) or {})
            rep[cap] = f"missing:{reason}" if reason else "configured"
    return rep


# 语义化门面 —— 业务代码唯一合法入口
def get_llm() -> LLMClient | None: return get("llm")
def get_vlm() -> VLMClient | None: return get("vlm")
def get_text_embedder() -> TextEmbedder | None: return get("text_embedding")
def get_visual_embedder() -> VisualEmbedder | None: return get("visual_embedding")
def get_reranker() -> Reranker | None: return get("reranker")
def get_ocr() -> OCREngine | None: return get("ocr")
def get_loader() -> Loader | None: return get("parser")

def reset_for_test() -> None:
    """测试用：清空装配缓存。"""
    _registry.cache_clear()