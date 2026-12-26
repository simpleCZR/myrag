"""结构化感知切分 + parent-child（§3.4.2，红线 4）。

输入：Loader.parse 返回的 blocks（[{type, text, page_no}]）。
输出：(parents, children)；所有偏移都指向 document_text(blocks) 的同一坐标系。

规则：
- 父块：按 block（段落/标题/表格）贪心装到 ≤ parent_size，不跨 size 硬切，除非单个 block 超长
- 子块：在父块内按句子（。！？!?；;\\n）贪心装到 ≤ child_size；超长单句才硬切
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


def _spans(blocks: Sequence[dict], sep: str) -> tuple[str, list[tuple[int, int, int]]]:
    """返回 (全文, [(block_start, block_end, page_no)])。"""
    parts, spans, pos = [], [], 0
    for b in blocks:
        text = b.get("text") or ""
        if not text.strip():
            continue
        if parts:
            pos += len(sep)
        spans.append((pos, pos + len(text), int(b.get("page_no") or 1)))
        parts.append(text)
        pos += len(text)
    return sep.join(parts), spans


def _hard_windows(start: int, end: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(s + size, end)) for s in range(start, end, size)]


def _pack(sentence_spans: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """把句子区间贪心装成 ≤ size 的窗口。超长单句先硬切。overlap 时新窗口起点回退到句边界。"""
    units: list[tuple[int, int]] = []
    for s, e in sentence_spans:
        units.extend(_hard_windows(s, e, size) if e - s > size else [(s, e)])
    units.sort()

    windows: list[tuple[int, int]] = []
    cur_s = cur_e = None
    for s, e in units:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif e - cur_s <= size:
            cur_e = e
        else:
            windows.append((cur_s, cur_e))
            # overlap：起点回退到「cur_e - overlap 之后最早的句首」
            back = cur_e - overlap
            prev = [u for u in units if u[0] >= back and u[1] <= cur_e]
            cur_s = prev[0][0] if overlap > 0 and prev else s
            cur_e = e
    if cur_s is not None:
        windows.append((cur_s, cur_e))
    return windows


class TextChunker:
    def __init__(self, cfg: ChunkConfig | None = None):
        self.cfg = cfg or ChunkConfig()

    def split(self, blocks: Sequence[dict]) -> tuple[list[Chunk], list[Chunk]]:
        cfg = self.cfg
        full, spans = _spans(blocks, cfg.block_sep)
        parents, children = [], []

        # ── 父块：按 block 贪心装 ──
        p_s = p_e = None
        def _flush_parent(s: int, e: int) -> None:
            if s is None or e is None or e <= s:
                return
            pc = Chunk(seq=len(parents), content=full[s:e], text_offset=(s, e),
                       page_no=(self._page(spans, s), self._page(spans, e - 1)),
                       placeholders=self._ph(full[s:e], 0))
            parents.append(pc)
            children.extend(self._children(full, spans, pc))

        for bs, be, _ in spans:
            if be - bs > cfg.parent_size:                 # 超长 block 单独硬切
                _flush_parent(p_s, p_e)
                p_s = p_e = None
                for s, e in _hard_windows(bs, be, cfg.parent_size):
                    _flush_parent(s, e)
                continue
            if p_s is None:
                p_s, p_e = bs, be
            elif be - p_s <= cfg.parent_size:
                p_e = be
            else:
                _flush_parent(p_s, p_e)
                p_s, p_e = bs, be
        _flush_parent(p_s, p_e)
        for i, c in enumerate(children):                 # 子块 seq 在整个文档内唯一（uq_chunks_doc_kind_seq）
            c.seq = i
        return parents, children

    def _children(self, full: str, spans, pc: Chunk) -> list[Chunk]:
        cfg = self.cfg
        sents = [(m.start(), m.end()) for m in _SENT_RE.finditer(pc.content) if m.end() > m.start()]
        base = pc.text_offset[0]
        out = []
        for s, e in _pack(sents, cfg.child_size, cfg.child_overlap):
            content = pc.content[s:e]
            out.append(Chunk(seq=len(out), content=content,
                            text_offset=(base + s, base + e),
                            page_no=(self._page(spans, base + s), self._page(spans, base + e - 1)),
                            parent_seq=pc.seq,
                            placeholders=self._ph(content, 0)))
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
