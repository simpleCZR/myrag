"""unit 测试不连库：get_principal 回查 users 的入口换成原样返回，令牌里的角色就当作库里的角色。

回查本身在 test_principal_recheck.py 里测：那个文件把这个桩覆盖掉，只把查库函数换成假的。"""
import pytest


@pytest.fixture(autouse=True)
def lookup_stub(monkeypatch):
    """每个 unit 测试都生效；要看真实回查的文件用同名 fixture 覆盖。"""
    from app.api import deps

    async def _same(principal):
        return principal

    monkeypatch.setattr(deps, "lookup_principal", _same)
