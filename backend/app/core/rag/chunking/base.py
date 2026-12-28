"""切分数据结构。尺寸单位为字符（中文≈1 token/字），默认值来自 §3.4.2：子 256 / 父 1024。"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import uuid

@dataclass(frozen=True)
class Placeholder:
    """图表占位符在 chunk.content 内的位置。切分只记录、不解析、不回插（回插在 prompt_assembler）。"""
    kind: str      # "TABLE" | "FIG"
    ref: str       # 占位符引用名
    offset: int    # content 内的字符偏移

@dataclass
class Chunk:
    seq: int                                # 同一文档内序号（父、子各自从 0 起）
    content: str
    text_offset: tuple[int, int]            # 在规范化全文 document_text 中的 [start, end)
    page_no: tuple[int, int]                # (起始页, 结束页)
    parent_seq: int | None = None           # 子块指向父块 seq；父块为 None
    placeholders: list[Placeholder] = field(default_factory=list)
    header_path: tuple[str, ...] = ()       # 所属章节的标题路径（从外到内）；文档没有标题就是空
    id: uuid.UUID | None = None               # 由 TextChunker.build_ids 填充（确定性 UUID，与 chunks.id 一致）

@dataclass(frozen=True)
class ChunkConfig:
    parent_size: int = 1024
    child_size: int = 256
    child_overlap: int = 0                  # 子块字符重叠；对齐到句边界
    block_sep: str = "\n\n"


# ─────────────── 标题路径的两种文本形态 ───────────────
HEADER_SEP = " > "                 # 存进 metadata、给人和模型看的形态

def format_header(header_path: Sequence[str]) -> str:
    """元组 → '员工手册 > 年假'。空元素丢掉，全空返回空串（Chroma metadata 要标量，用空串不用 None）。"""
    return HEADER_SEP.join(h for h in header_path if h)

def index_text(header: Sequence[str] | str, content: str) -> str:
    """进向量索引、给 reranker 看的文本：标题路径一行，正文一行。

    header 接受元组（来自 Chunk）或已格式化的字符串（来自 metadata）。没有标题就原样返回 content，
    所以旧数据、无标题文档的向量文本不变。全文索引不用它，见 models._sync_seg。"""
    head = header.strip() if isinstance(header, str) else format_header(header)
    return f"{head}\n{content}" if head else content
