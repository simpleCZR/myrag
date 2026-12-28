"""M03-① chunking UT：parent-child 结构、偏移坐标系、确定性 id、占位符完整性、按标题分节。"""
import pytest

from app.core.rag.chunking import ChunkConfig, TextChunker
from app.core.rag.chunking.text_chunker import document_text

CFG = ChunkConfig(parent_size=200, child_size=50, child_overlap=0)

def blocks(*texts: str, page: int = 1) -> list[dict]:
    return [{"type": "text", "text": t, "page_no": page} for t in texts]

def heading(text: str, level: int = 1, page: int = 1) -> dict:
    return {"type": "heading", "text": text, "level": level, "page_no": page}

# ─────────────── 结构与尺寸 ───────────────
def test_parent_child_sizes_and_linkage():
    text = "第一句。第二句。第三句。第四句。" * 30          # 单 block 360 字 > parent 200 → 按句子切
    parents, children = TextChunker(CFG).split(blocks(text))
    assert len(parents) >= 2 and all(len(p.content) <= 200 for p in parents)
    assert children and all(len(c.content) <= 50 for c in children)
    assert {c.parent_seq for c in children} == set(range(len(parents)))
    for c in children:
        assert parents[c.parent_seq].text_offset[0] <= c.text_offset[0] < c.text_offset[1] <= parents[c.parent_seq].text_offset[1]

def test_parents_cover_document_text_in_order():
    bl = blocks("甲" * 80, "乙" * 80, "丙" * 80)             # 每 80 字：甲+乙 装进一个父块，丙单独
    full = document_text(bl)
    parents, _ = TextChunker(CFG).split(bl)
    assert parents[0].content == "甲" * 80 + "\n\n" + "乙" * 80
    assert parents[1].content == "丙" * 80
    assert [(s, e) for s, e in (p.text_offset for p in parents)] == [(0, 162), (164, 244)]
    full = document_text(bl)
    assert all(full[s:e] == p.content for p in parents for s, e in [p.text_offset])

def test_children_tile_parent_without_overlap():
    bl = blocks("。".join(f"句子{i}" for i in range(40)) + "。")
    parents, children = TextChunker(CFG).split(bl)
    pc = parents[0]
    cs = [c for c in children if c.parent_seq == pc.seq]
    assert cs[0].text_offset[0] == pc.text_offset[0]
    assert cs[-1].text_offset[1] == pc.text_offset[1]
    assert all(a.text_offset[1] == b.text_offset[0] for a, b in zip(cs, cs[1:]))   # overlap=0 → 无缝

def test_empty_and_blank_input():
    assert TextChunker(CFG).split([]) == ([], [])
    assert TextChunker(CFG).split(blocks("", "   ")) == ([], [])

# ─────────────── 页码 ───────────────
def test_page_range_spans_blocks():
    bl = [{"type": "text", "text": "a" * 80, "page_no": 1}, {"type": "text", "text": "b" * 80, "page_no": 7}]
    parents, children = TextChunker(CFG).split(bl)
    assert parents[0].page_no == (1, 7)
    assert children[-1].page_no == (7, 7)

# ─────────────── 占位符 ───────────────
def test_placeholders_recorded_and_never_split():
    bl = blocks("前文。[[TABLE:t1]] 后文。[[FIG:f1]] 结尾。" * 5)
    parents, children = TextChunker(CFG).split(bl)
    hits = [p for c in children for p in c.placeholders]
    assert {(p.kind, p.ref) for p in hits} == {("TABLE", "t1"), ("FIG", "f1")}
    for c in children:                                   # 边界没切在占位符中间
        assert c.content.count("[[") == c.content.count("]]")
    for c in children:
        for p in c.placeholders:
            assert c.content[p.offset:].startswith(f"[[{p.kind}:{p.ref}]]")

# ─────────────── 确定性 id（红线 11） ───────────────
def test_ids_deterministic_and_content_sensitive():
    cfg = ChunkConfig(parent_size=100, child_size=30, child_overlap=0)   # 60 字 / 66 字 → 各自成父块

    def ids(*texts: str) -> list[str]:
        parents, children = TextChunker(cfg).split(blocks(*texts))
        TextChunker(cfg).build_ids("docA", parents + children)
        return [c.id for c in parents + children]

    a = ids("第一段内容。" * 10, "第二段内容。" * 10)
    b = ids("第一段内容。" * 10, "第二段内容。" * 10)
    assert a == b                       # 同输入同 id

    c = ids("第一段内容。" * 10, "第二段内容X。" * 10)
    assert a[0] == c[0]                 # 父块 0（只含第一段）id 不变
    assert a[1] != c[1]                 # 父块 1（第二段内容改了）id 改变
    assert a[2] == c[2]                 # 父块 0 的首个子块也不受影响
    assert a != c

def test_ids_depend_on_doc_id():
    bl = blocks("内容。" * 20)
    c1 = TextChunker(CFG).split(bl)[1]
    c2 = TextChunker(CFG).split(bl)[1]
    TextChunker(CFG).build_ids("docA", c1)
    TextChunker(CFG).build_ids("docB", c2)
    assert c1[0].id != c2[0].id

def test_child_seq_is_unique_across_whole_document():
    parents, children = TextChunker(CFG).split(blocks("第一句。第二句。第三句。第四句。" * 30))
    assert len({c.parent_seq for c in children}) >= 2        # 确实跨了多个父块
    assert [c.seq for c in children] == list(range(len(children)))   # uq_chunks_doc_kind_seq 的前提

# ─────────────── 按标题分节（语义分块） ───────────────
def test_sections_follow_headings_and_carry_header_path():
    bl = [heading("员工手册"), {"type": "paragraph", "text": "总则正文。", "page_no": 1},
          heading("年假", 2), {"type": "paragraph", "text": "年假十五天。", "page_no": 1},
          heading("病假", 2), {"type": "paragraph", "text": "病假要交证明。", "page_no": 1}]
    parents, children = TextChunker(ChunkConfig(parent_size=40, child_size=50)).split(bl)
    assert [p.header_path for p in parents] == [("员工手册",), ("员工手册", "年假"), ("员工手册", "病假")]
    assert parents[1].content == "年假\n\n年假十五天。"                  # 父块带标题原文
    assert [(c.parent_seq, c.content, c.header_path) for c in children] == [
        (0, "总则正文。", ("员工手册",)),                                   # 子块是纯正文，标题只在 header_path
        (1, "年假十五天。", ("员工手册", "年假")), (2, "病假要交证明。", ("员工手册", "病假"))]
    full = document_text(bl)
    assert all(full[s:e] == p.content for p in parents for s, e in [p.text_offset])   # 父块仍然覆盖全文
    assert all(parents[c.parent_seq].text_offset[0] <= c.text_offset[0]
               < c.text_offset[1] <= parents[c.parent_seq].text_offset[1] for c in children)

def test_long_section_splits_at_sentence_boundary_keeps_header():
    body = "。".join(f"规则{i}" for i in range(40)) + "。"                 # 190 字，超过 parent 60
    bl = [heading("考勤管理"), {"type": "paragraph", "text": body, "page_no": 1}]
    parents, children = TextChunker(ChunkConfig(parent_size=60, child_size=50)).split(bl)
    assert len(parents) == 4 and all(len(p.content) <= 60 for p in parents)
    assert all(p.header_path == ("考勤管理",) for p in parents)        # 同一节切出的父块共用标题路径
    assert all(p.content.endswith(("。", "！", "？", "；")) for p in parents[1:])   # 不再按字符硬切
    assert all(p.content.startswith("规则") for p in parents[1:])
    assert {c.parent_seq for c in children} == set(range(len(parents)))

def test_heading_level_pops_the_stack():
    bl = [heading("A", 1), {"type": "paragraph", "text": "正文。", "page_no": 1},
          heading("B", 2), {"type": "paragraph", "text": "正文。", "page_no": 1},
          heading("C", 2), {"type": "paragraph", "text": "正文。", "page_no": 1},
          heading("D", 1), {"type": "paragraph", "text": "正文。", "page_no": 1}]
    parents, _ = TextChunker(ChunkConfig(parent_size=40, child_size=50)).split(bl)
    assert [p.header_path for p in parents] == [("A",), ("A", "B"), ("A", "C"), ("D",)]

def test_blocks_without_headings_form_one_section():
    parents, children = TextChunker(ChunkConfig(parent_size=40, child_size=50)).split(
        [{"type": "text", "text": "第一段。", "page_no": 1}, {"type": "text", "text": "第二段。", "page_no": 1}])
    assert all(p.header_path == () for p in parents)
    assert all(c.header_path == () for c in children)

def test_heading_only_section_keeps_parent_but_has_no_children():
    """文档标题和分组标题：父块照常生成保住全文覆盖，但没有可检索的正文就不出子块。"""
    bl = [heading("员工手册"), heading("第一章 考勤", 2), {"type": "paragraph", "text": "打卡时间为九点。", "page_no": 1}]
    parents, children = TextChunker(ChunkConfig(parent_size=40, child_size=50)).split(bl)
    assert [p.header_path for p in parents] == [("员工手册",), ("员工手册", "第一章 考勤")]
    assert [p.content for p in parents] == ["员工手册", "第一章 考勤\n\n打卡时间为九点。"]
    assert [(c.content, c.header_path) for c in children] == [("打卡时间为九点。", ("员工手册", "第一章 考勤"))]


def test_children_are_pure_body_in_document_coordinates():
    """标题原文不进子块；子块偏移仍然指向全文，`full[s:e] == content` 成立。"""
    bl = [heading("年假"), {"type": "paragraph", "text": "年假十五天。", "page_no": 1},
          heading("病假", 2), {"type": "paragraph", "text": "病假要交证明。", "page_no": 1}]
    parents, children = TextChunker(ChunkConfig(parent_size=40, child_size=50)).split(bl)
    assert [c.content for c in children] == ["年假十五天。", "病假要交证明。"]
    full = document_text(bl)
    assert all(full[s:e] == c.content for c in children for s, e in [c.text_offset])
