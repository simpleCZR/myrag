"""访问日志：响应头回 request_id、请求内的日志带同一个 id、不记敏感内容、异常请求也记。"""
import logging

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.errors import install_error_handlers
from app.api.middleware.logging import RequestLoggingMiddleware
from app.core.logging_setup import current_request_id

logger = logging.getLogger("sample")


def make_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)
    install_error_handlers(app)

    @app.get("/echo")
    async def echo() -> dict:
        logger.info("inside handler")
        return {"ok": True}

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("unexpected")

    return app


async def get(path: str, headers: dict | None = None, *, raise_exc: bool = True):
    async with AsyncClient(transport=ASGITransport(app=make_app(), raise_app_exceptions=raise_exc),
                           base_url="http://test") as client:
        return await client.get(path, headers=headers)


async def test_generates_id_echoes_it_and_logs_once(caplog):
    caplog.set_level(logging.INFO)
    r = await get("/echo")
    rid = r.headers["x-request-id"]
    assert len(rid) == 32 and rid.isalnum()          # 32 位十六进制
    inside = next(rec for rec in caplog.records if rec.message == "inside handler")
    access = next(rec for rec in caplog.records if rec.message.startswith("access:"))
    assert inside.request_id == rid == access.request_id   # 同一请求的日志是同一个 id
    assert access.message == f"access: GET /echo 200 " + access.message.rsplit(" ", 1)[1]
    assert current_request_id() is None                   # 请求结束就清，不漏给后面


async def test_reuses_id_from_gateway(caplog):
    caplog.set_level(logging.INFO)
    r = await get("/echo", {"X-Request-ID": "gw-42"})
    assert r.headers["x-request-id"] == "gw-42"


async def test_unsafe_incoming_id_is_replaced(caplog):
    caplog.set_level(logging.INFO)
    r = await get("/echo", {"X-Request-ID": "bad id\nFORGED line"})
    assert r.headers["x-request-id"] not in ("bad id\nFORGED line",)
    assert "FORGED" not in caplog.text                      # 带换行的值进不了日志


async def test_never_logs_query_string_or_headers(caplog):
    """只看应用自己的日志：caplog 还会收到 httpx 测试客户端的请求日志，那不是服务端记的。"""
    caplog.set_level(logging.INFO)
    await get("/echo?token=SECRET&sig=abc", {"Authorization": "Bearer TOPSECRET"})
    ours = "\n".join(r.getMessage() for r in caplog.records
                     if r.name == "access" or r.name == "sample" or r.name.startswith("app."))
    assert "SECRET" not in ours and "TOPSECRET" not in ours
    assert "access: GET /echo 200" in ours                   # 只有路径



async def test_unhandled_exception_is_logged_as_500(caplog):
    caplog.set_level(logging.INFO)
    r = await get("/boom", raise_exc=False)
    assert r.status_code == 500 and "access: GET /boom 500" in caplog.text


async def test_two_requests_get_different_ids(caplog):
    caplog.set_level(logging.INFO)
    first, second = await get("/echo"), await get("/echo")
    assert first.headers["x-request-id"] != second.headers["x-request-id"]
