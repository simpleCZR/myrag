"""应用日志：格式和级别生效；request_id 贴在请求内的日志上；配错了直接报错。"""
import json
import logging

import pytest

import app.core.logging_setup as ls


@pytest.fixture
def restore_root():
    """改了根 logger 和 httpx 的级别，测完还原，不影响后面的测试。"""
    root = logging.getLogger()
    level, handlers = root.level, root.handlers[:]
    httpx_level = logging.getLogger("httpx").level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(httpx_level)


def test_console_format_and_request_id(restore_root, capsys):
    ls.configure_logging(level="debug", fmt="console")
    ls.set_request_id("abc123")
    logging.getLogger("sample").info("hello %s", "world")
    ls.clear_request_id()
    logging.getLogger("sample").info("outside")
    inside, outside = capsys.readouterr().out.strip().splitlines()
    assert "INFO [sample] hello world rid=abc123" in inside
    assert outside.endswith("outside")                # 请求外的日志不带 rid


def test_json_format_level_and_exception(restore_root, capsys):
    ls.configure_logging(level="info", fmt="json")
    log = logging.getLogger("sample")
    ls.set_request_id("r1")
    log.debug("filtered out")
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("failed")
    ls.clear_request_id()
    log.info("plain")
    first, second = (json.loads(line) for line in capsys.readouterr().out.strip().splitlines())
    assert first["level"] == "error" and first["request_id"] == "r1"
    assert "ValueError: boom" in first["exc_info"]     # 堆栈留下，排查全靠它
    assert "request_id" not in second and second["msg"] == "plain"


def test_level_filters_debug(restore_root, capsys):
    ls.configure_logging(level="warning", fmt="console")
    logging.getLogger("sample").info("not shown")
    logging.getLogger("sample").warning("shown")
    out = capsys.readouterr().out
    assert "not shown" not in out and "WARNING" in out


@pytest.mark.parametrize("kw", [{"level": "verbose"}, {"fmt": "xml"}])
def test_bad_config_is_rejected(kw):
    with pytest.raises(ValueError):
        ls.configure_logging(**kw)


def test_uvicorn_loggers_share_root_format(restore_root):
    ls.configure_logging()
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv = logging.getLogger(name)
        assert uv.handlers == [] and uv.propagate is True   # 不再自己输出，交给根处理器
    assert logging.getLogger("uvicorn.access").level == logging.WARNING   # 访问日志只记一份

def test_third_party_url_logging_is_off(restore_root):
    """httpx 的请求日志带完整 URL（含 query），默认关掉，签名和密钥不能进日志。"""
    ls.configure_logging()
    assert logging.getLogger("httpx").level == logging.WARNING
