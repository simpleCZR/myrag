"""提示词版本化（§3.5.9，红线 29）：一文件一提示词，front-matter 带 version。
修改提示词必须跑 golden_set。"""
from __future__ import annotations

import pathlib

_DIR = pathlib.Path(__file__).parent


def load_prompt(name: str) -> tuple[str, str]:
    """返回 (正文, version)。front-matter 只支持扁平 key: value，不引入 yaml 依赖。"""
    raw = (_DIR / f"{name}.md").read_text(encoding="utf-8")
    assert raw.startswith("---\n"), f"{name}.md: missing front-matter"
    _, head, body = raw.split("---\n", 2)
    meta = {k.strip(): v.strip().strip('"')
           for k, v in (line.split(": ", 1) for line in head.strip().splitlines())}
    return body.lstrip("\n"), meta["version"]
