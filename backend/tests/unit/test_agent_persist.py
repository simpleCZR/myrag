"""persist 纯逻辑单测：stop_reason → status、答案提取、steps → tool_calls 行。真库落库在 tests/db。"""
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core.agent import persist
from app.core.db.models import StopReason, ToolCallStatus, TurnStatus


def test_turn_status_mapping_fails_closed():
    assert persist.turn_status(StopReason.final) == TurnStatus.completed
    assert persist.turn_status(StopReason.forced) == TurnStatus.completed          # 触顶不是故障
    assert persist.turn_status(StopReason.interrupted) == TurnStatus.waiting_user
    assert persist.turn_status(StopReason.failed) == TurnStatus.failed
    assert persist.turn_status(StopReason.cancelled) == TurnStatus.cancelled
    assert persist.turn_status(None) == TurnStatus.failed                        # 异常退出不能留成 running
    assert persist.turn_status("nonsense") == TurnStatus.failed


def test_answer_is_last_ai_message():
    messages = [HumanMessage("q"), AIMessage("草稿"), ToolMessage("r", tool_call_id="c"), AIMessage("正式")]
    assert persist.answer_of(messages) == "正式"
    assert persist.answer_of([HumanMessage("q")]) == ""
    assert persist.answer_of([]) == ""


def test_rows_from_steps():
    steps = [{"call_id": "c1", "name": "knowledge_search", "args_masked": {"query": "q"}, "status": "ok", "result": "命中"},
             {"call_id": "c2", "name": "boom", "args_masked": {}, "status": "failed", "error": "ValueError: bad"},
             {"call_id": "c3", "name": "danger", "args_masked": {}, "status": "running"}]
    rows = persist.rows_from_steps(steps, "00000000-0000-0000-0000-000000000001", "t1")
    assert [r.seq for r in rows] == [1, 2, 3]
    assert rows[0].result == {"text": "命中"} and rows[0].error_msg == "" and isinstance(rows[0].finished_at, datetime)
    assert rows[1].status == ToolCallStatus.failed and "ValueError" in rows[1].error_msg and rows[1].result is None
    assert rows[2].status == ToolCallStatus.running and rows[2].finished_at is None and rows[2].error_msg == ""
    assert rows[0].tool_name == "knowledge_search" and rows[0].args == {"query": "q"}


def test_rows_from_steps_uses_step_timestamps():
    steps = [{"call_id": "c1", "name": "knowledge_search", "args_masked": {}, "status": "ok",
        "result": "{\"text\": \"x\"}", "started_at": 1700000000.5, "finished_at": 1700000001.5},
    {"call_id": "c2", "name": "knowledge_search", "args_masked": {}, "status": "running", "started_at": 1700000000.5}]
    rows = persist.rows_from_steps(steps, "00000000-0000-0000-0000-000000000001", "t1")
    assert rows[0].started_at == datetime.fromtimestamp(1700000000.5, tz=timezone.utc)
    assert rows[0].finished_at == datetime.fromtimestamp(1700000001.5, tz=timezone.utc)
    assert rows[1].started_at == datetime.fromtimestamp(1700000000.5, tz=timezone.utc)
    assert rows[1].finished_at is None
