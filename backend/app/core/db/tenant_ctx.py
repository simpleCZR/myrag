"""租户上下文：所有写入的 tenant_id 唯一来源，禁止业务代码手填。

机制：
- ContextVar 保存当前请求租户（auth 依赖在请求入口 set_tenant）
- Session before_flush 事件统一盖章：new 对象自动填 tenant_id；
  显式赋值与上下文不符 → 当场抛错（脏数据不落库）
- 业务请求必须先 set_tenant；系统级写入（迁移、后台任务）不 set 时跳过盖章
"""
from __future__ import annotations

from contextvars import ContextVar

from sqlalchemy.orm import Session

_current: ContextVar[str | None] = ContextVar("current_tenant", default=None)


def set_tenant(tenant_id: str) -> None:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string")
    _current.set(tenant_id)


def current_tenant() -> str:
    tid = _current.get()
    if tid is None:
        raise RuntimeError("tenant context not set; call set_tenant() first")
    return tid


def _stamp(obj) -> None:
    tid = _current.get()
    if tid is None:
        raise RuntimeError(
            f"writing {type(obj).__name__} without tenant context")
    existing = getattr(obj, "tenant_id", None)
    if existing not in (None, tid):
        raise ValueError(
            f"tenant mismatch on {type(obj).__name__}: "
            f"obj={existing!r} ctx={tid!r}")
    obj.tenant_id = tid


def _before_flush(session, flush_context, instances) -> None:
    if _current.get() is None:
        return  # 系统级写入放行；业务请求入口必须 set_tenant
    for obj in session.new:
        if hasattr(obj, "tenant_id"):
            _stamp(obj)


# 导入即生效（幂等：SQLAlchemy 对同一 listener 引用不重复注册）
from sqlalchemy import event  # noqa: E402

event.listen(Session, "before_flush", _before_flush)

def clear_tenant() -> None:
    """请求/任务结束时清掉，避免同一任务复用时把租户带给下一段逻辑。"""
    _current.set(None)
