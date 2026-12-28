"""结构化感知切分 + parent-child（§3.4.2，红线 4）。

输入：Loader.parse 返回的 blocks（[{type, text, page_no}]）；type == "heading" 的是标题（带 level）。
输出：(parents, children)；所有偏移都指向 document_text(blocks) 的同一坐标系。

规则：
- 分节：遇到标题开新的一节，header_path 是从文档一级标题到当前标题的路径（层级由 loader 给）
- 父块：一节内按 block 贪心装到 ≤ parent_size，不跨标题；单个 block 超长时才在它内部按句子切，
  超长单句才硬切。同一节切出的父块共用 header_path。父块带标题原文：它是文档全文的一段，
  命中子块后取出来给模型看，但不进任何索引
- 子块：只从一节的正文 block 切，标题原文不进子块。标题信息在 header_path 里随元数据进索引；
  向量化和全文索引的文本由 index_text(header_path, content) 拼出，标题只出现一次。
  只有标题、没有正文的小节不产生子块，父块照常保留
- 子块在父块正文内按句子（。！？!?；;\n）贪心装到 ≤ child_size
- 占位符 [[TABLE:x]] / [[FIG:x]] 原样保留在 content，并记录偏移
- id = hash(doc_id + text_offset 起点 + content)（红线 11，upsert 幂等）
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from app.core.utils.ids import deterministic_uuid
from app.core.rag.chunking.base import Chunk, ChunkConfig, Placeholder

_SENT_RE = re.compile(r"[^。！？!?；;\n]*[。！？!?；;\n]?")
_PH_RE = re.compile(r"\[\[(TABLE|FIG):([^\]]+?)\]\]")


def document_text(blocks: Sequence[dict], sep: str = "\n\n") -> str:
    return sep.join((b.get("text") or "") for b in blocks)

def _spans(blocks: Sequence[dict], sep: str) -> tuple[str, list[tuple[int, int, int]], list[dict]]:
    """返回 (全文, [(block_start, block_end, page_no)], 留下来的 block)。空 block 跳过，两个列表一一对齐。"""
    parts, spans, kept, pos = [], [], [], 0
    for b in blocks:
        text = b.get("text") or ""
        if not text.strip():
            continue
        if parts:
            pos += len(sep)
        spans.append((pos, pos + len(text), int(b.get("page_no") or 1)))
        kept.append(b)
        parts.append(text)
        pos += len(text)
    return sep.join(parts), spans, kept

def _hard_windows(start: int, end: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(s + size, end)) for s in range(start, end, size)]

def _pack(units: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """把区间贪心装成 ≤ size 的窗口。超长单元先硬切。overlap 时新窗口起点回退到单元边界。"""
    split: list[tuple[int, int]] = []
    for s, e in units:
        split.extend(_hard_windows(s, e, size) if e - s > size else [(s, e)])
    split.sort()
    windows: list[tuple[int, int]] = []
    cur_s = cur_e = None
    for s, e in split:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif e - cur_s <= size:
            cur_e = e
        else:
            windows.append((cur_s, cur_e))
            # overlap：起点回退到「cur_e - overlap 之后最早的单元起点」
            back = cur_e - overlap
            prev = [u for u in split if u[0] >= back and u[1] <= cur_e]
            cur_s = prev[0][0] if overlap > 0 and prev else s
            cur_e = e
    if cur_s is not None:
        windows.append((cur_s, cur_e))
    return windows

def _units(full: str, bs: int, be: int, size: int) -> list[tuple[int, int]]:
    """父块的打包单位：block 本身；单个 block 超长时降到句子。"""
    if be - bs <= size:
        return [(bs, be)]
    return [(bs + m.start(), bs + m.end()) for m in _SENT_RE.finditer(full[bs:be]) if m.end() > m.start()]

def _sections(kept: Sequence[dict]) -> list[tuple[int, int, tuple[str, ...]]]:
    """按标题把 block 下标分节：[(起始 block, 结束 block, header_path)]。"""
    out: list[tuple[int, int, tuple[str, ...]]] = []
    stack: list[str] = []
    start = 0
    for i, b in enumerate(kept):
        if b.get("type") != "heading" or not (b.get("text") or "").strip():
            continue
        if i > start:
            out.append((start, i, tuple(stack)))
        try:
            level = int(b.get("level"))
        except (TypeError, ValueError):
            level = len(stack) + 1
        level = max(1, min(6, level))
        stack = stack[:level - 1] + [b["text"].strip()]
        start = i
    if len(kept) > start:
        out.append((start, len(kept), tuple(stack)))
    return out


class TextChunker:
    def __init__(self, cfg: ChunkConfig | None = None):
        self.cfg = cfg or ChunkConfig()

    def split(self, blocks: Sequence[dict]) -> tuple[list[Chunk], list[Chunk]]:
        cfg = self.cfg
        full, spans, kept = _spans(blocks, cfg.block_sep)
        parents: list[Chunk] = []
        children: list[Chunk] = []
        for sec_start, sec_end, path in _sections(kept):
            body = [i for i in range(sec_start, sec_end) if kept[i].get("type") != "heading"]
            units = sorted(u for i in range(sec_start, sec_end) for u in _units(full, *spans[i][:2], cfg.parent_size))
            child_units = sorted(u for i in body for u in _units(full, *spans[i][:2], cfg.child_size))
            for s, e in _pack(units, cfg.parent_size, 0):                 # 父块不重叠
                pc = Chunk(seq=len(parents), content=full[s:e], text_offset=(s, e),
                           page_no=(self._page(spans, s), self._page(spans, e - 1)),
                           placeholders=self._ph(full[s:e], 0), header_path=path)
                parents.append(pc)
                inside = [(u_s, u_e) for u_s, u_e in child_units if s <= u_s and u_e <= e]
                children.extend(self._children(full, spans, pc, inside))
        for i, c in enumerate(children):                 # 子块 seq 在整个文档内唯一（uq_chunks_doc_kind_seq）
            c.seq = i
        return parents, children

    def _children(self, full: str, spans, pc: Chunk, units: list[tuple[int, int]]) -> list[Chunk]:
        """把父块范围内的正文单元装成子块。units 为空（只有标题的小节）就不出子块。"""
        cfg = self.cfg
        out: list[Chunk] = []
        for s, e in _pack(units, cfg.child_size, cfg.child_overlap):
            content = full[s:e]
            out.append(Chunk(seq=len(out), content=content, text_offset=(s, e),
                            page_no=(self._page(spans, s), self._page(spans, e - 1)),
                            parent_seq=pc.seq, placeholders=self._ph(content, 0), header_path=pc.header_path))
        return out

    @staticmethod
    def _page(spans, offset: int) -> int:
        for s, e, p in spans:
            if s <= offset < e:
                return p
        return spans[-1][2] if spans else 1

    @staticmethod
    def _ph(content: str, base: int) -> list[Placeholder]:
        return [Placeholder(m.group(1), m.group(2), base + m.start()) for m in _PH_RE.finditer(content)]

    def build_ids(self, doc_id: str, chunks: Sequence[Chunk]) -> None:
        for c in chunks:
            kind = "parent" if c.parent_seq is None else "child"
            c.id = deterministic_uuid(doc_id, kind, str(c.text_offset[0]), c.content)
