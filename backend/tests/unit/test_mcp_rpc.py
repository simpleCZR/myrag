"""JSON-RPC 编解码 + 传输抽象契约（§3.5.8）。"""
import pytest

from app.core.mcp.rpc import JsonRpcError, notification, parse_reply, request
from app.core.mcp.transport import Transport, TransportError


def test_request_ids_increase_and_notification_has_no_id():
    a, b = request("tools/list"), request("tools/list", {"x": 1})
    assert a["jsonrpc"] == "2.0" and "params" not in a
    assert b["id"] == a["id"] + 1 and b["params"] == {"x": 1}
    n = notification("notifications/initialized")
    assert "id" not in n and n["jsonrpc"] == "2.0"


def test_parse_reply_returns_result_or_raises_error():
    assert parse_reply({"jsonrpc": "2.0", "id": 7, "result": [1]}, 7) == [1]
    with pytest.raises(JsonRpcError) as e:
        parse_reply({"jsonrpc": "2.0", "id": 8, "error": {"code": -32601, "message": "nope", "data": 1}}, 8)
    assert (e.value.code, e.value.message, e.value.data) == (-32601, "nope", 1) and str(e.value) == "[-32601] nope"


@pytest.mark.parametrize("msg", [
    {"jsonrpc": "2.0", "id": 9, "result": 1},        # 期望 id 7：不符
    {"jsonrpc": "1.0", "id": 7, "result": 1},        # 版本不对
    {"jsonrpc": "2.0", "id": 7},                     # 既无 result 也无 error
    {"id": 7, "result": 1},                           # 缺 jsonrpc
    {"jsonrpc": "2.0", "id": 7, "error": "oops"},    # error 不是规范对象
    [1, 2], "x", None,                                 # 根本不是对象
])
def test_parse_reply_rejects_malformed(msg):
    with pytest.raises(TransportError):
        parse_reply(msg, 7)


def test_transport_is_abstract_and_error_is_runtime():
    class Half(Transport):
        async def start(self) -> None: ...
    with pytest.raises(TypeError):
        Half()                        # request / notify / close 未实现：不能实例化
    assert issubclass(TransportError, RuntimeError)
    assert TransportError("x", cause=ValueError("y")).cause.__class__ is ValueError
