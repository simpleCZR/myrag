"""中英文混合分词（方案 B）。索引侧（写入 chunks.content_seg）与查询侧（FTS 查询词）必须用同一函数，
否则词元对不上。jieba 首次调用加载词典约 1s，进程内只发生一次。"""
from __future__ import annotations

import re

_WORD = re.compile(r"\w")


def segment(text: str) -> list[str]:
    """精确模式切词；只保留含字母/数字/CJK 的词（标点在 'simple' 下不产生词元）。"""
    import jieba  # 延迟导入：未装/未用到时不影响启动

    return [t for t in jieba.cut(text) if _WORD.search(t)]
