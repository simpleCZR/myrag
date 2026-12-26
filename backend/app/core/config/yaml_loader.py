"""三级覆盖链：env > configs/{profile}.yaml > base.yaml > 代码默认（附录A）"""
from __future__ import annotations

import yaml
import copy
from pathlib import Path
import os
from typing import Any

CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", Path(__file__).resolve().parents[3] / "configs"))

def _deep_copy(base:dict, override:dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_copy(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_profile(profile:str|None = None) -> dict[str, Any]:
    profile = profile or os.environ.get("CONFIG_PROFILE", "single_laptop")
    merged:dict[str, Any] = {}
    for name in ('base.yaml', f'{profile}.yaml'):
        p = CONFIG_DIR / name
        if p.exists():
            merged = _deep_copy(merged, yaml.safe_load(p.read_text("utf-8")) or {})
    prefix = "CONFIG_ENV_"
    for k, v in os.environ.items():
        if k.startswith(prefix):
            path = k[len(prefix):].lower().split('__')
            node = merged
            for seg in path[:-1]:
                node = node.setdefault(seg, {})
            node[path[-1]] = _parse_scalar(v)
    return merged


def _parse_scalar(val: str):
    low = val.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(val)
    except ValueError:
        try:
            return float(val)
        except:
            return val