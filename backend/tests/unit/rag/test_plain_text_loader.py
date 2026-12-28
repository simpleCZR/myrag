"""纯文本解析器：标题识别（ATX / 编号 / 无编号短行）、段落规则、分页。"""
import pytest

from app.core.rag.loaders.base import UnsupportedFileError
from app.core.rag.loaders.plain_text import TextLoader, blocks_from_text

def heading(text, level, page=1):
    return {"type": "heading", "text": text, "level": level, "page_no": page}

def para(text, page=1):
    return {"type": "paragraph", "text": text, "page_no": page}

def test_md_atx_headings_and_paragraphs():
    doc = "# 员工手册\n\n公司规定。\n第二行同一段。\n\n## 考勤\n迟到要扣钱。\n\n### 年假\n\n年假十五天。\n"
    assert blocks_from_text(doc, md=True) == [
        heading("员工手册", 1), para("公司规定。\n第二行同一段。"),
        heading("考勤", 2), para("迟到要扣钱。"),
        heading("年假", 3), para("年假十五天。")]

def test_txt_numbered_headings_and_levels():
    doc = ("第一章 总则\n公司依法办事。\n第二章 考勤管理\n一、年假\n年假十五天。\n\n病假\n\n病假要交证明。\n"
           "3.1 加班\n加班要审批。\n3.1.1 调休\n调休要申请。\n")
    assert blocks_from_text(doc, md=False) == [
        heading("第一章 总则", 1), para("公司依法办事。"),
        heading("第二章 考勤管理", 1), heading("一、年假", 1), para("年假十五天。"),
        heading("病假", 2),                                  # 紧跟编号标题的无编号短行：降一级
        para("病假要交证明。"),
        heading("3.1 加班", 2), para("加班要审批。"),          # 多级编号：层级 = 点数 + 1
        heading("3.1.1 调休", 3), para("调休要申请。")]

def test_bare_short_lines_in_a_row_are_siblings():
    doc = "第一章 假期\n\n年假\n\n年假十五天。\n\n病假\n\n病假要交证明。\n"
    levels = [(b["text"], b["level"]) for b in blocks_from_text(doc, md=False) if b["type"] == "heading"]
    assert levels == [("第一章 假期", 1), ("年假", 2), ("病假", 2)]        # 连续两个无编号短行同级

def test_ordinary_short_lines_are_not_headings():
    doc = "3 天后截止，请尽快提交。\n\n特此通知。\n\n- 列表项不是标题\n\n（附）说明材料\n"
    blocks = blocks_from_text(doc, md=False)
    assert [b["type"] for b in blocks] == ["paragraph"] * 4

def test_numbers_that_are_not_numbering_are_not_headings():
    # 两条都没有句号结尾，卡的不是「标题不以句号结尾」那条早退，而是编号正则本身
    doc = "1.5万元以下的部分\n\n3.5倍工资的加班费\n\n2024 年度的统计结果\n\n工龄满 10 年的员工\n"
    blocks = blocks_from_text(doc, md=False)
    assert [b["type"] for b in blocks] == ["paragraph", "paragraph", "paragraph", "heading"]
    # 最后一行是无编号短行规则下已接受的取舍：形态上它和一个小节标题无法区分

def test_txt_heading_must_be_separated_by_blank_line():
    doc = "病假\n病假要交证明。\n"
    assert blocks_from_text(doc, md=False) == [para("病假"), para("病假要交证明。")]

def test_page_breaks_count_pages():
    doc = "第一页内容。\f\f第二章 年假\n年假十五天。"
    assert blocks_from_text(doc, md=False) == [
        para("第一页内容。", 1), heading("第二章 年假", 1, 3), para("年假十五天。", 3)]

async def test_unsupported_suffix():
    with pytest.raises(UnsupportedFileError):
        await TextLoader().parse(b"x", "a.pdf")

async def test_txt_decode_and_single_line_paragraphs():
    blocks = await TextLoader().parse("第一章 总则\n正文一。\n正文二。".encode("gb18030"), "a.txt")
    assert blocks == [heading("第一章 总则", 1), para("正文一。"), para("正文二。")]
