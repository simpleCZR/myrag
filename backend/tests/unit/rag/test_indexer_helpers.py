"""indexer 的纯逻辑部分和纯文本解析器（不需要数据库）：failed_items 汇总、解码与分页。"""

import pytest

from app.core.rag.consistency import ChunkWrite, StepOutcome, SyncReport, SyncStep
from app.core.rag.indexer import failed_items_from
from app.core.rag.loaders.base import UnsupportedFileError
from app.core.rag.loaders.plain_text import TextLoader, decode

def test_failed_items_lists_only_unsettled_chunk_steps():
    a, b, c = "a", "b", "c"
    report = SyncReport("d1", [a, b, c], ["old"])
    report.record_ok(SyncStep.FTS, [ChunkWrite(id=a, doc_id="d1"), ChunkWrite(id=b, doc_id="d1")])
    report.record_ok(SyncStep.VECTOR, [ChunkWrite(id=a, doc_id="d1")])
    report.record_failed(SyncStep.VECTOR, [b])                 # b 向量失败；c 两步都没跑完
    report.errors[SyncStep.VECTOR] = "ConnectionError: chroma down"
    report.delete_outcomes[SyncStep.FTS] = StepOutcome.INDEXED

    items = failed_items_from(report)

    assert len(items) == 3                                    # b 向量 1 条，c 两步 2 条；a 两条都成功不出
    assert {i["step"] for i in items if i["id"] == b} == {"vector"} and items[0]["type"] == "chunk"
    assert all(i["retry_count"] == 0 for i in items)
    assert any(i["reason"] == "ConnectionError: chroma down" for i in items if i["id"] == b)

async def test_text_loader_pages_and_bom():
    text = "第一页的内容。\f\n第二页的内容。\n"
    blocks = await TextLoader().parse(text.encode("utf-8-sig"), "a.md")
    assert [b["page_no"] for b in blocks] == [1, 2]           # 空白页被跳过，页码保持原编号
    assert [b["text"] for b in blocks] == ["第一页的内容。", "第二页的内容。"]
    assert all(b["type"] == "paragraph" for b in blocks)
    assert decode("\ufeffabc".encode()) == "abc"              # BOM 被去掉

async def test_text_loader_falls_back_to_gb18030():
    blocks = await TextLoader().parse("中文内容".encode("gb18030"), "a.txt")
    assert blocks[0]["text"] == "中文内容"

async def test_text_loader_rejects_unsupported_suffix():
    with pytest.raises(UnsupportedFileError, match="pdf"):
        await TextLoader().parse(b"%PDF-1.7", "a.pdf")
