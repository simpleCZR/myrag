"""解析器抽象（§2.5.1）。业务代码只认 Loader，不出现 docling / mineru 的具体类。"""
from __future__ import annotations

from typing import Protocol


class UnsupportedFileError(ValueError):
    """文件类型没有对应的解析器。"""


class Loader(Protocol):
    """原件字节 + 文件名 → 规范化 block 列表 [{type, text, page_no, ...}]。

    返回空列表表示解析后无内容，由 indexer 判定为失败。
    """

    async def parse(self, data: bytes, filename: str) -> list[dict]: ...
