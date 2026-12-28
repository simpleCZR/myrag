"""纯文本解析器（.txt / .md / .markdown / .text）：解码 → 按换页符 \\f 分页 → 标题 / 段落 block。

输出 block：
- 标题 {type: "heading", text, level, page_no}：语义分块按它分节
- 正文 {type: "paragraph", text, page_no}

标题识别：
- .md 认 ATX 标题（# 到 ######）；.txt 和 .md 都认编号标题：第三章 / 3.1 / 3.1.2 / 一、
- 单独成行、不超过 30 字、没有标点的短行也当标题：前后必须有空行隔开
- 认不出标题的文档整篇是一节，照常入库，只是没有标题路径
"""
from __future__ import annotations

import re
from pathlib import Path

from app.core.rag.loaders.base import UnsupportedFileError

_SUFFIXES = (".txt", ".md", ".markdown", ".text")
_MD = (".md", ".markdown")

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_CHAPTER = re.compile(r"^第[一二三四五六七八九十百零〇\d]{1,4}[章节条款部分篇]\s*\S.{0,29}$")
# 多级编号 3.1 / 3.1.2：层级 = 点数 + 1。编号后必须是分隔符或空白，1.5万元 这类不算标题
_NUM_N = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){1,3})(?:[、.．]\s*|\s+)\S.{0,29}$")
# 一级编号 1、 / 1. / 1.年假：分隔符后是空白，或非数字非空白的字符
_NUM_1 = re.compile(r"^\d{1,3}[、.．](?:\s+|(?=[^\d\s]))\S.{0,29}$")
_CN_ITEM = re.compile(r"^[一二三四五六七八九十]{1,3}[、.．]\s*\S.{0,29}$")
_NO_PUNCT = re.compile(r"[。！？；，,.!?;:：…]")
_NOT_HEADING = ("(", "（", "-", "*", "+", ">", "•", "·", "|")
_SENT_END = ("。", "！", "？", "；", ";")


def decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "gb18030"):          # 先去 BOM；Windows 上中文文件常见 GBK 系编码
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法解码文本文件：既不是 UTF-8 也不是 GB18030")


def _heading(line: str, *, md: bool, standalone: bool, prev_level: int, prev_bare: bool):
    """返回 (层级, 标题文本, 是否无编号短行) 或 None。

    prev_level / prev_bare 决定无编号短行的层级：紧跟在别的标题之后降一级；
    连续两个无编号短行算同级。没编号的标题本身不带层级信息，只能这样推。
    """
    if line.endswith(_SENT_END):
        return None                                    # 标题不以句号结尾
    m = _MD_HEADING.match(line) if md else None
    if m:
        return len(m.group(1)), m.group(2).strip(), False
    if _CHAPTER.match(line) or _NUM_1.match(line) or _CN_ITEM.match(line):
        return 1, line, False
    m = _NUM_N.match(line)
    if m:
        return m.group(1).count(".") + 1, line, False
    if (standalone and len(line) <= 30 and not line[0].isdigit()
            and not _NO_PUNCT.search(line)
            and not line.startswith(_NOT_HEADING) and not line.endswith((")", "）"))):
        level = prev_level if prev_bare and prev_level else min(6, prev_level + 1)
        return level, line, True
    return None


def blocks_from_text(text: str, *, md: bool) -> list[dict]:
    lines: list[tuple[str, int]] = []                 # (行, 页码)
    for no, page in enumerate(text.split("\f"), 1):
        lines += [(ln, no) for ln in page.split("\n")]

    out: list[dict] = []
    para: list[str] = []
    para_page = 1
    prev_level, prev_bare = 0, False

    def _flush() -> None:
        if para:
            out.append({"type": "paragraph", "text": "\n".join(para), "page_no": para_page})
            para.clear()

    for i, (raw, page) in enumerate(lines):
        line = raw.strip()
        if not line:
            _flush()                                  # 空行结束段落（.md 的段落规则）
            continue
        h = _heading(line, md=md, standalone=(i + 1 == len(lines) or not lines[i + 1][0].strip()),
                     prev_level=prev_level, prev_bare=prev_bare)
        if h:
            _flush()
            level, title, bare = h
            out.append({"type": "heading", "text": title, "level": level, "page_no": page})
            prev_level, prev_bare = level, bare
        elif md:
            if not para:
                para_page = page
            para.append(line)
        else:
            out.append({"type": "paragraph", "text": line, "page_no": page})   # .txt：一行一段
    _flush()
    return out


class TextLoader:
    async def parse(self, data: bytes, filename: str) -> list[dict]:
        suffix = Path(filename).suffix.lower()
        if suffix not in _SUFFIXES:
            raise UnsupportedFileError(f"没有 {suffix!r} 的解析器: {filename}")
        return blocks_from_text(decode(data), md=suffix in _MD)
