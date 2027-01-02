"""统一错误与响应（§3.2）：响应包 {code, message, data}，错误码见 constants.ErrorCode。"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config.constants import ErrorCode

logger = logging.getLogger(__name__)


class ApiResponse(BaseModel):
    code: int = ErrorCode.OK
    message: str = "ok"
    data: Any = None


HTTP_STATUS: dict[int, int] = {
    ErrorCode.OK: 200, ErrorCode.BAD_PARAM: 400, ErrorCode.UNSUPPORTED_FILE: 400,
    ErrorCode.UNAUTHENTICATED: 401, ErrorCode.FORBIDDEN: 403, ErrorCode.NOT_FOUND: 404,
    ErrorCode.DUPLICATE_CONTENT: 409, ErrorCode.BUDGET_EXCEEDED: 422, ErrorCode.RATE_LIMITED: 429,
    ErrorCode.RETRIEVAL_FAILED: 500, ErrorCode.GENERATION_FAILED: 500, ErrorCode.GPU_OOM: 500,
    ErrorCode.INTERNAL: 500, ErrorCode.NOT_AWAITING_APPROVAL: 409, ErrorCode.APPROVAL_TIMEOUT: 409, ErrorCode.AGENT_TURN_ABORTED: 500, ErrorCode.DEPENDENCY_UNAVAILABLE: 503,
}


class ApiError(Exception):
    """业务代码主动拒绝请求时抛它，由统一的处理器变成响应包。"""

    def __init__(self, code: int, message: str, *, data: Any = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = message
        self.status = HTTP_STATUS[self.code]
        self.data = data


def _json(code: int, message: str, *, status: int | None = None, data: Any = None) -> JSONResponse:
    return JSONResponse(
        status_code=status or HTTP_STATUS[code],
        content={"code": int(code), "message": message, "data": data},
    )


async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return _json(exc.code, exc.message, status=exc.status, data=exc.data)


async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    # 不回显 input 和 ctx：表单字段可能含密码这类值，ctx 里是异常对象
    errors = [{k: v for k, v in e.items() if k not in ("input", "ctx")} for e in exc.errors()]
    return _json(ErrorCode.BAD_PARAM, "参数校验失败", data=jsonable_encoder(errors))


async def _http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = {404: ErrorCode.NOT_FOUND, 401: ErrorCode.UNAUTHENTICATED,
            403: ErrorCode.FORBIDDEN}.get(exc.status_code, ErrorCode.BAD_PARAM)
    return _json(code, str(exc.detail), status=exc.status_code)


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled error: %s %s", request.method, request.url.path, exc_info=exc)
    return _json(ErrorCode.INTERNAL, "服务器内部错误")


def install_error_handlers(app) -> None:
    """在任何路由注册之前调用。四类错误全部走同一个响应包，前端只认一种格式。"""
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _validation)
    app.add_exception_handler(StarletteHTTPException, _http_exception)
    app.add_exception_handler(Exception, _unhandled)
