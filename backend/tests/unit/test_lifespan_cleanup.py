"""进程生命周期的失败路径（MB7）：startup 抛异常时清理要放行原异常，业务库小池要被真正关闭。

tests/db/test_lifespan.py 覆盖真实库下的正常路径；这里把 I/O 全部换掉，只盯 finally。
背景：lifespan.py 的清理路径曾因缺 import inspect 抛 NameError，把原始的连接拒绝异常顶掉。
"""
from types import SimpleNamespace

import pytest

import app.lifespan as lifespan
from app.core.rag.tables import query as tables_query


async def _fail_startup(monkeypatch, calls: list[str], *, business_dispose) -> None:
    """库连不上：startup 第一处 await 就抛。返回前断言原异常原样穿透、清理按序走完。"""
    boom = ConnectionRefusedError("db down")

    async def fail_reconcile(queue):
        raise boom

    async def dispose_engine():
        calls.append("dispose_engine")

    class FakeQueue:
        async def close(self):
            calls.append("queue.close")

    settings = SimpleNamespace(logging=SimpleNamespace(level="INFO", fmt="console"))
    monkeypatch.setattr(lifespan, "get_settings", lambda *a, **k: settings)
    monkeypatch.setattr(lifespan, "configure_logging", lambda **kw: None)
    monkeypatch.setattr(lifespan, "init_engine", lambda: None)
    monkeypatch.setattr(lifespan, "get_queue", lambda *a, **k: FakeQueue())
    monkeypatch.setattr(lifespan, "_startup_reconcile", fail_reconcile)
    monkeypatch.setattr(lifespan, "dispose_engine", dispose_engine)
    # 延迟导入：lifespan 在 finally 里 from …query import dispose_business_engines，打到模块属性上才生效
    monkeypatch.setattr(tables_query, "dispose_business_engines", business_dispose)

    with pytest.raises(ConnectionRefusedError) as exc:
        async with lifespan.lifespan(SimpleNamespace(state=SimpleNamespace())):
            pass  # 没走到 yield

    assert exc.value is boom, "清理路径把原始异常换掉了"


async def test_startup_failure_awaits_business_dispose_in_order(monkeypatch):
    calls: list[str] = []

    async def dispose_business():
        calls.append("dispose_business")

    await _fail_startup(monkeypatch, calls, business_dispose=dispose_business)
    # 先关队列，再关主库，最后关业务库小池；dispose_business 出现 = coroutine 被真正 await 过
    assert calls == ["queue.close", "dispose_engine", "dispose_business"]


async def test_startup_failure_accepts_sync_business_dispose(monkeypatch):
    calls: list[str] = []

    def sync_dispose():
        return None

    await _fail_startup(monkeypatch, calls, business_dispose=sync_dispose)
    # 非可等待对象：inspect.isawaitable 为假，不 await 也不报错
    assert calls == ["queue.close", "dispose_engine"]
