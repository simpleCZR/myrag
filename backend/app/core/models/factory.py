"""模型底座工厂：models.yaml 装配单例；缺配置=能力缺失（记 degraded，不启动失败）。
红线 23：业务代码不得 import providers 具体类，一律走 get_xxx()。

llm 支持角色（§2.5 模型分级）：models.yaml 的 llm 下写 light / strong。
只写 light 时 strong 与它共用同一份配置和同一个实例；兼容平铺写法（llm.provider），此时两个角色共用。"""
from __future__ import annotations

import asyncio
import importlib
import os
from functools import lru_cache
from typing import Any, TYPE_CHECKING
from pathlib import Path
import yaml
import weakref

if TYPE_CHECKING:
    from .base import LLMClient, VLMClient, TextEmbedder, VisualEmbedder, Reranker, OCREngine, Loader
    from langchain_core.language_models import BaseChatModel


CAPABILITY_PROVIDERS = {
    "llm": ("llm", "LLMClient"),
    "vlm": ("vlm", "VLMClient"),
    "text_embedding": ("text_embedding", "TextEmbedder"),
    "visual_embedding": ("visual_embedding", "VisualEmbedder"),
    "reranker": ("reranker", "Reranker"),
    "ocr": ("ocr", "OCREngine"),
    "parser": ("parser", "Loader"),
}
LLM_ROLES = ("light", "strong")
DEFAULT_ROLE = "strong"      # get_llm() 不带角色：最终作答用


@lru_cache(maxsize=1)
def _registry() -> dict[str, Any]:
    return {"instances": {}, "missing": {}, "config": _load_models_yaml()}


def _env_key(cfg: dict) -> str | None:
    env_name = cfg.get("api_key_env")
    return os.environ.get(env_name) if env_name else None


def _build(capability: str, cfg: dict[str, Any]):
    """按 provider 名装载 providers/_ 模块并实例化。
    约定：providers/ 目录下一 provider 一文件，模块导出 build(config) 工厂函数。"""
    provider = cfg["provider"]
    mod_name = f"app.core.models.providers.{provider}"
    mod = importlib.import_module(mod_name)
    return mod.build(cfg)


def _load_models_yaml() -> dict[str, Any]:
    path = os.environ.get("MODELS_YAML", Path(__file__).resolve().parents[3] / "configs" / "models.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f.read() or "{}") or {}


def _norm_role(role: str | None) -> str:
    role = role or DEFAULT_ROLE
    if role not in LLM_ROLES:
        raise ValueError(f"unknown llm role: {role!r}, expected one of {LLM_ROLES}")
    return role


def _llm_slot(section: dict, role: str) -> tuple[str, dict | None]:
    """返回 (缓存键, 这个角色实际使用的配置)。键相同 = 共用同一个实例。"""
    if "provider" in section:                    # 平铺写法：两个角色共用
        return "llm", section
    if section.get(role):
        return f"llm.{role}", section[role]
    other = "light" if role == "strong" else "strong"
    if section.get(other):                       # 只配了一个角色：另一个与它共用
        return f"llm.{other}", section[other]
    return f"llm.{role}", None


def _slot(capability: str, role: str | None) -> tuple[str, dict | None]:
    if capability == "llm":
        return _llm_slot(_registry()["config"].get("llm") or {}, _norm_role(role))
    return capability, _registry()["config"].get(capability) or {}


def _resolve(key: str, cfg: dict | None, build) -> Any:
    """通用的查缓存→查缺失→装配；装配失败按能力缺失处理，不让启动失败（红线 18）。"""
    reg = _registry()
    if key in reg["instances"]:
        return reg["instances"][key]
    if key in reg["missing"]:
        return None
    if not cfg or not cfg.get("provider"):
        reg["missing"][key] = "not configured"
        return None
    if cfg.get("api_key_env") and not _env_key(cfg):
        reg["missing"][key] = f"env {cfg['api_key_env']} missing"
        return None
    try:
        inst = build(cfg)
    except Exception as e:  # noqa: BLE001 —— 配置/实现问题按能力缺失降级，不让启动失败
        reg["missing"][key] = f"build failed: {type(e).__name__}: {e}"
        return None
    reg["instances"][key] = inst
    return inst


def get(capability: str, role: str | None = None):
    """获取能力实例；未配置/缺 key/装配失败 → 返回 None（调用方按降级矩阵处理，红线 18）。"""
    if capability not in CAPABILITY_PROVIDERS:
        raise KeyError(f"unknown capability: {capability}")
    key, cfg = _slot(capability, role)
    return _resolve(key, cfg, lambda c: _build(capability, c))



# ───────────── LLM 并发闸（§2.5.2 第 5 条，红线 28）─────────────
# 闸按事件循环建（生产一进程一循环 = 进程一份；pytest 每用例新循环，按进程建会撞 loop）。
# llm_max_concurrency 是「每进程」语义：api_workers > 1 或独立 worker 时总并发 = 进程数 × 本值；全局限流走 Redis（集群档）。
# 只拦异步调用（ainvoke / astream / abatch）；同步 invoke / stream 生产无调用方，不拦。
# get_llm 的 chat_stream 路径本期不过闸（当前无生产调用方；有消费者时在同一处补）。


class LLMGateTimeout(RuntimeError):
    """排队超过 node_timeout_seconds 仍拿不到并发名额：按模型故障处理（调用方整轮 failed）。"""


_GATES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()    # 循环销毁即回收


def _gate() -> asyncio.Semaphore:
    from app.core.config.settings import get_settings    # 延迟 import：单测可替换
    loop = asyncio.get_running_loop()
    sem = _GATES.get(loop)
    if sem is None:
        sem = _GATES[loop] = asyncio.Semaphore(get_settings().agent.llm_max_concurrency)
    return sem


async def _acquire() -> asyncio.Semaphore:
    from app.core.config.settings import get_settings
    sem = _gate()
    try:
        await asyncio.wait_for(sem.acquire(), get_settings().agent.node_timeout_seconds)
    except asyncio.TimeoutError:
        raise LLMGateTimeout("llm gate: queue timeout") from None
    return sem


class _GatedModel:
    """工厂出口的闸壳：异步调用先拿名额再交给内层模型；bind_tools 返回的绑定对象同样带闸；
    其余属性原样转发。LangGraph 的 messages 回调经 contextvar 到达内层，壳不碰 config。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __repr__(self) -> str:
        return f"_GatedModel({self._inner!r})"

    def bind_tools(self, tools: Any, **kw: Any) -> "_GatedModel":
        return _GatedModel(self._inner.bind_tools(tools, **kw))

    async def ainvoke(self, input: Any, config: Any = None, **kw: Any) -> Any:
        sem = await _acquire()
        try:
            return await self._inner.ainvoke(input, config, **kw)
        finally:
            sem.release()

    async def astream(self, input: Any, config: Any = None, **kw: Any):
        sem = await _acquire()
        try:
            async for chunk in self._inner.astream(input, config, **kw):
                yield chunk
        finally:
            sem.release()

    async def abatch(self, inputs: list[Any], config: Any = None, **kw: Any) -> list[Any]:
        # 每个输入各占一个名额：批内并发同样受闸限制
        return list(await asyncio.gather(*(self.ainvoke(x, config, **kw) for x in inputs)))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
def get_chat_model(role: str | None = None) -> BaseChatModel | None:
    """LangGraph 用的 LangChain 聊天模型，与 get_llm 读同一份配置（§2.5，红线 23）。
    provider 没实现 build_chat_model → 按能力缺失返回 None。重试交给降级链，这里 max_retries=0。"""
    key, cfg = _slot("llm", role)

    def _build_chat(c: dict):
        mod = importlib.import_module(f"app.core.models.providers.{c['provider']}")
        builder = getattr(mod, "build_chat_model", None)
        if builder is None:
            raise TypeError(f"provider {c['provider']} has no build_chat_model")
        return _GatedModel(builder(c))

    return _resolve(f"chat.{key}", cfg, _build_chat)


def _missing_reason(cfg: dict[str, Any]) -> str | None:
    """不实例化，只看配置是否具备装配条件。"""
    if not cfg.get("provider"):
        return "not configured"
    if cfg.get("api_key_env") and not _env_key(cfg):
        return f"env {cfg['api_key_env']} missing"
    return None


def _status(key: str, cfg: dict | None) -> str:
    reg = _registry()
    if key in reg["instances"]:
        return "ok"
    if key in reg["missing"]:
        return f"missing:{reg['missing'][key]}"
    reason = _missing_reason(cfg or {})
    return f"missing:{reason}" if reason else "configured"


def capability_report() -> dict[str, str]:
    """启动自检/看板用：{capability: ok | configured | missing:原因}。
    只读配置，不实例化（懒加载，§3.4.7）。llm 恒有 "llm" 键（strong 实际解析到的那份）；
    角色写法下另报 "llm.light"。"""
    reg = _registry()
    rep: dict[str, str] = {}
    for cap in CAPABILITY_PROVIDERS:
        if cap == "llm":
            section = reg["config"].get("llm") or {}
            rep["llm"] = _status(*_llm_slot(section, DEFAULT_ROLE))
            if "provider" not in section and section.get("light"):
                rep["llm.light"] = _status(*_llm_slot(section, "light"))
        else:
            rep[cap] = _status(cap, reg["config"].get(cap) or {})
    return rep


# 语义化门面 —— 业务代码唯一合法入口
def get_llm(role: str | None = None) -> LLMClient | None: return get("llm", role)
def get_vlm() -> VLMClient | None: return get("vlm")
def get_text_embedder() -> TextEmbedder | None: return get("text_embedding")
def get_visual_embedder() -> VisualEmbedder | None: return get("visual_embedding")
def get_reranker() -> Reranker | None: return get("reranker")
def get_ocr() -> OCREngine | None: return get("ocr")
def get_loader() -> Loader | None: return get("parser")


def reset_for_test() -> None:
    """测试用：清空装配缓存。"""
    _registry.cache_clear()
