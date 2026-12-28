"""内置解析器（零外部依赖）：把 app/core/rag/loaders 下的纯文本 Loader 接到 factory。

约定（与 fake.py / local.py 一致）：导出 build(config)。
支持 .txt / .md / .markdown / .text；其它后缀由 TextLoader 抛 UnsupportedFileError。
"""
from __future__ import annotations

from app.core.rag.loaders.plain_text import TextLoader


def build(config: dict) -> TextLoader:
    return TextLoader()