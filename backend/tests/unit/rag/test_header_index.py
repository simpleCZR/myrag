"""标题路径贯通：切分 → 写入 metadata → 分词派生（标题 A / 正文 B）→ reranker / 提示词。不连库。"""
from app.core.db.models import Chunk, _sync_seg
from app.core.rag.chunking import TextChunker
from app.core.rag.chunking.base import format_header, index_text
from app.core.rag.embedders.writes import build_chunk_writes
from app.core.rag.loaders.plain_text import TextLoader
from app.core.rag.prompt_assembler import build_messages, fallback_answer
from app.core.rag.retriever import SearchHit, apply_rerank
from app.core.rag.segment import segment

# ─────────────── 形态 ───────────────
def test_index_text_puts_header_on_its_own_line():
    assert index_text(("员工手册", "年假"), "由直属主管审批") == "员工手册 > 年假\n由直属主管审批"
    assert index_text("员工手册 > 年假", "由直属主管审批") == "员工手册 > 年假\n由直属主管审批"
    assert index_text(("员工手册", ""), "正文") == "员工手册\n正文"          # 空标题丢掉
    assert index_text((), "正文") == "正文" == index_text("", "正文")       # 无标题原样返回

def test_format_header():
    assert format_header(("员工手册", "考勤", "年假")) == "员工手册 > 考勤 > 年假"
    assert format_header(()) == ""

# ─────────────── 切分 → 写入 ───────────────
HEAD_DOC = "# 员工手册\n\n## 年假\n\n由直属主管审批。\n"

async def _writes():
    blocks = await TextLoader().parse(HEAD_DOC.encode(), "a.md")
    parents, children = TextChunker().split(blocks)
    TextChunker().build_ids("docA", parents + children)
    return build_chunk_writes("docA", "kb9", children, [[1.0]] * len(children)), children

async def test_writes_carry_header_and_clean_content():
    writes, children = await _writes()
    assert [w.metadata["header_path"] for w in writes] == ["员工手册 > 年假"]      # 只有标题的小节不出子块
    assert writes[0].content == children[0].content == "由直属主管审批。"         # 纯正文，没有标题行
    assert "年假" not in writes[0].content and "员工手册 > 年假" not in writes[0].content

async def test_embedded_text_carries_header_for_vector_search():
    """向量化的文本 = 标题路径 + content：问「年假」时这句能被召回，靠的是标题，且标题只出现一次。"""
    writes, _ = await _writes()
    assert writes[0].content.count("年假") == 0
    assert index_text(writes[0].metadata["header_path"], writes[0].content).count("年假") == 1

# ─────────────── 分词派生 ───────────────
def test_segments_split_header_and_body():
    """标题进 header_seg，正文进 content_seg，两列分开 tsv 才能分别标 A / B。"""
    row = Chunk(content="由直属主管审批", metadata_={"header_path": "员工手册 > 年假"})
    _sync_seg(row, True)
    assert set(row.header_seg.split()) == set(segment("员工手册 > 年假"))
    assert set(row.content_seg.split()) == set(segment("由直属主管审批"))

def test_segments_without_header():
    row = Chunk(content="由直属主管审批", metadata_={})
    _sync_seg(row, True)
    assert row.header_seg is None                               # 没标题是 NULL，coalesce 成空串
    assert set(row.content_seg.split()) == set(segment("由直属主管审批"))

def test_segments_recomputed_when_only_header_changes():
    """只改 metadata 不改 content 也要重算：监听器从只盯 content 改成盯两者的原因。"""
    row = Chunk(content="由直属主管审批", metadata_={"header_path": "员工手册 > 年假"})
    _sync_seg(row, True)
    row.metadata_ = {}
    _sync_seg(row, False)                    # 更新路径：历史里 metadata_ 有变化，必须重算
    assert row.header_seg is None
    assert set(row.content_seg.split()) == set(segment("由直属主管审批"))

# ─────────────── reranker / 提示词 ───────────────
def hit(content="由直属主管审批", header="员工手册 > 年假"):
    return SearchHit("c1", 0.9, {"doc_id": "d1", "kb_id": "kb1", "content": content, "header_path": header})

class RecordingReranker:
    def __init__(self):
        self.docs = None

    async def rerank(self, query, docs):
        self.docs = list(docs)
        return [(i, 1.0) for i in range(len(docs))]

async def test_reranker_sees_header():
    rr = RecordingReranker()
    bare = SearchHit("c2", 0.5, {"content": "没有标题的块"})
    await apply_rerank(rr, "年假谁批", [hit(), bare])
    assert rr.docs == ["员工手册 > 年假\n由直属主管审批", "没有标题的块"]

def test_prompt_shows_section_above_each_block():
    messages = build_messages("年假谁批", [hit(), hit("没有标题", "")])
    last = messages[-1]["content"]
    assert "<资料 1>（章节：员工手册 > 年假）\n由直属主管审批" in last
    assert "<资料 2>\n没有标题" in last                                  # 无标题不加括号
    assert "章节路径" in messages[0]["content"]                         # system 里声明它是定位信息

def test_fallback_answer_carries_header():
    text = fallback_answer([hit()])
    assert "[1] 员工手册 > 年假\n由直属主管审批" in text
