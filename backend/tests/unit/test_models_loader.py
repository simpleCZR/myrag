"""解析器契约只有一份：TextLoader、工厂装配出的 loader、models 侧协议三者的 parse 签名一致。

不用 isinstance：协议没标 @runtime_checkable 时不允许，而且它只看方法名，不看签名。
"""

import inspect

from app.core.models import factory
from app.core.models.base import Loader as ModelsLoader
from app.core.rag.loaders.plain_text import TextLoader

SAMPLE = "第一段\n\n第二段\n\n\n".encode("utf-8")


def _norm(annotation):
    """注解可能是字符串、普通类型、或带参数的泛型别名；统一成文本再比较。"""
    if isinstance(annotation, str):
        return annotation
    if hasattr(annotation, "__origin__"):           # list[dict] 这类泛型别名：取 __name__ 会丢参数
        return str(annotation)
    return getattr(annotation, "__name__", str(annotation))   # bytes → "bytes"


def _contract(parse) -> tuple:
    """去掉 self 后的 (参数名及注解, 返回注解, 是否协程)。"""
    sig = inspect.signature(parse)
    params = tuple((p.name, _norm(p.annotation)) for p in list(sig.parameters.values())[1:])
    return params, _norm(sig.return_annotation), inspect.iscoroutinefunction(parse)


async def test_factory_loader_returns_block_list():
    loader = factory.get_loader()
    assert loader is not None
    blocks = await loader.parse(SAMPLE, "a.txt")
    assert [b["text"] for b in blocks] == ["第一段", "第二段"]
    assert all(b["type"] == "text" and b["page_no"] >= 1 for b in blocks)


async def test_all_loaders_share_one_parse_contract():
    loader = factory.get_loader()
    assert loader is not None
    expected = _contract(TextLoader.parse)
    assert expected[1:] == (("list[dict]", True))       # 返回 block 列表，而且是异步方法
    assert _contract(type(loader).parse) == expected
    assert _contract(ModelsLoader.parse) == expected
