"""向量库租户策略（§3.3）：共享 collection + metadata 过滤。

- collection 只按 {能力}_{model_ver} 划分（红线 10：换模型必换 collection，杜绝静默混检），不按租户分库
- 所有检索必须带 kb_id 过滤；空过滤直接拒绝，禁止跨租户全量检索
- 单租户升格（专用 collection/库）后置，届时只需替换 collection_name 的实现
"""
from __future__ import annotations

import re
from collections.abc import Sequence

_KNOWN_KINDS = ("text", "image")


def collection_name(model_ver: str, kind: str = "text") -> str:
    if kind not in _KNOWN_KINDS:
        raise ValueError(f"未知向量能力类型: {kind}")
    if not (model_ver or "").strip():
        raise ValueError("model_ver 不能为空（collection 名必须绑定模型版本）")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model_ver.strip())
    return f"rag_{kind}_{safe}"


def kb_filter(kb_ids: Sequence[str]) -> dict:
    """Chroma where 过滤：kb_id ∈ 给定集合（去重保序）。空集合视为配置错误。

    只有一个条件，不包 $and：Chroma 要求 $and / $or 下至少两个子表达式。
    """
    ids = list(dict.fromkeys(k for k in kb_ids if k))
    if not ids:
        raise ValueError("禁止无 kb 过滤的全量检索")
    return {"kb_id": {"$in": ids}}
