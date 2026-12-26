"""纯文本解析器（.txt / .md / .markdown / .text）：解码 → 按换页符 \\f 分页 → 文本 block。

PDF / Office 接入 Docling 或 MinerU 之后再走它们；这里是纯文本文件的最短路径，也用于测试。
"""
from __future__ import annotations

from pathlib import Path

from app.core.rag.loaders.base import UnsupportedFileError

_SUFFIXES = (".txt", ".md", ".markdown", ".text")


def decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "gb18030"):          # 先去 BOM；Windows 上中文文件常见 GBK 系编码
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法解码文本文件：既不是 UTF-8 也不是 GB18030")


class TextLoader:
    async def parse(self, data: bytes, filename: str) -> list[dict]:
        if Path(filename).suffix.lower() not in _SUFFIXES:
            raise UnsupportedFileError(f"没有 {Path(filename).suffix!r} 的解析器: {filename}")
        return [{"type": "text", "text": page.strip(), "page_no": no}
                for no, page in enumerate(decode(data).split("\f"), 1) if page.strip()]

