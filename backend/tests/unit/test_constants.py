"""带持久化值的枚举只能在 db.models 定义一份。"""


def test_persisted_enums_not_duplicated_in_constants():
    from app.core.config import constants
    assert not hasattr(constants, "DocStatus")
    assert not hasattr(constants, "TurnRoute")
    assert not hasattr(constants, "ChunkType")


def test_deterministic_id_is_stable_and_parts_are_separated():
    from app.core.utils.ids import deterministic_id
    assert deterministic_id("d", "child", "10", "abc") == deterministic_id("d", "child", "10", "abc")
    assert deterministic_id("d", "child", "1", "0abc") != deterministic_id("d", "child", "10", "abc")


def test_turn_status_lives_in_models_not_constants():
    # 第 2 步：turns.status 的枚举只有 db.models 一份
    from app.core.config import constants
    from app.core.db import models
    assert not hasattr(constants, "TurnStatus")
    assert [s.value for s in models.TurnStatus] == [
        "running", "waiting_user", "completed", "failed", "cancelled"]


def test_sse_events_for_agent_streaming():
    from app.core.config.constants import SSEEvent
    assert {SSEEvent.STEP, SSEEvent.TOOL_CALL, SSEEvent.TOOL_RESULT, SSEEvent.INTERRUPT} == {
        "step", "tool_call", "tool_result", "interrupt"}
    # wire name == member name lowercased: no silent drift between enum and protocol
    assert [x.value for x in SSEEvent] == [x.name.lower() for x in SSEEvent]


def test_every_error_code_has_http_status():
    # ApiError does HTTP_STATUS[self.code]; a code without mapping would be a KeyError at request time
    from app.api.errors import HTTP_STATUS
    from app.core.config.constants import ErrorCode
    # IntEnumLike is a plain int subclass: no metaclass, not iterable -> collect members from vars()
    codes = {v for k, v in vars(ErrorCode).items() if k.isupper() and isinstance(v, int)}
    assert codes and set(HTTP_STATUS) == codes, codes ^ set(HTTP_STATUS)
    assert HTTP_STATUS[ErrorCode.NOT_AWAITING_APPROVAL] == 409
    assert HTTP_STATUS[ErrorCode.APPROVAL_TIMEOUT] == 409
    assert HTTP_STATUS[ErrorCode.AGENT_TURN_ABORTED] == 500
