"""应用日志：统一的处理器、级别、格式；以及把当前请求的 request_id 带到每条日志上。"""
from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar

LEVELS = {"debug": logging.DEBUG, "info": logging.INFO,
          "warning": logging.WARNING, "error": logging.ERROR}

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

_record_factory_installed = False


def set_request_id(value: str) -> str:
    _request_id.set(value)
    return value


def clear_request_id() -> None:
    """请求结束时清掉，避免同一个任务复用时把 id 带给下一段逻辑。"""
    _request_id.set(None)


def current_request_id() -> str | None:
    return _request_id.get()


def _install_record_factory() -> None:
    """每条记录在生成就带上当前 request_id：之后任何处理器都读得到，不只是我们自己的。"""
    global _record_factory_installed
    if _record_factory_installed:
        return
    make_record = logging.getLogRecordFactory()

    def with_request_id(*args, **kwargs):
        record = make_record(*args, **kwargs)
        record.request_id = _request_id.get()
        return record

    logging.setLogRecordFactory(with_request_id)
    _record_factory_installed = True


class ConsoleFormatter(logging.Formatter):
    """一行一条：时间 级别 [模块] 内容，请求内的日志再跟一个 rid。"""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s [%(name)s] %(message)s",
                         "%Y-%m-%d %H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        rid = getattr(record, "request_id", None)
        return f"{line} rid={rid}" if rid else line


class JsonFormatter(logging.Formatter):
    """给日志采集器读的格式。"""

    def format(self, record: logging.LogRecord) -> str:
        obj = {
            "ts": self.formatTime(record, "%Y-%m-%d %H:%M:%S%z"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = getattr(record, "request_id", None)
        if rid:
            obj["request_id"] = rid
        if record.exc_info:
            obj["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(obj, ensure_ascii=False)


def configure_logging(*, level: str = "info", fmt: str = "console") -> None:
    """进程启动时调一次。配错了直接抛错，不带病启动。"""
    if level not in LEVELS:
        raise ValueError(f"logging.level 必须是 {sorted(LEVELS)} 之一，现在是 {level!r}")
    if fmt not in ("console", "json"):
        raise ValueError(f"logging.fmt 必须是 console 或 json，现在是 {fmt!r}")

    _install_record_factory()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ConsoleFormatter() if fmt == "console" else JsonFormatter())

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(LEVELS[level])

    # uvicorn 自己的处理器和格式都不要了，它的日志走根处理器，和应用的格式一致
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv = logging.getLogger(name)
        uv.handlers.clear()
        uv.propagate = True
    # 访问日志由 RequestLoggingMiddleware 记，uvicorn 的那份关掉，不然每个请求记两遍
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    # httpx 自己的请求日志带完整 URL，query 里可能有签名和密钥；应用对外调用的细节由调用方按需记
    logging.getLogger("httpx").setLevel(logging.WARNING)
