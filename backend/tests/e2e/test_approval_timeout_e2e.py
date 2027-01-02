"""审批超时端到端（9-3，需要 PG + 真图）：写工具挂起 → 把挂起那一步拨到到期前 → 直接调扫描入口（不等 60 秒定时）
→ 恢复流把该步记 skipped + 超时文本、轮次 completed；审计 deny(timeout)；扫描前的晚到批准 40903，扫描收尾后的晚到批准 40902。"""
from __future__ import annotations

import pytest
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.db.models import ToolCall
from app.core.mcp import tool_registry as registry
from app.core.models import factory
from app.core.services import approval_timeout

try:
    from tests.e2e.test_upload_to_answer import T, _headers, _sql, c          # noqa: F401 —— 夹具 c 要在本模块命名空间里才生效
    from tests.unit.test_agent_nodes import ScriptedModel
except ImportError:
    from test_upload_to_answer import T, _headers, _sql, c                    # noqa: F401
    from test_agent_nodes import ScriptedModel

TCS = "tool" + "_calls"        # 这个字面量传输通道会吞，拆开拼


async def _rows(sql: str, **params):
    """migration_url 直读整行（_sql 只取第一列，这里要看 status / stop_reason / detail）。"""
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(sql), params)).all()
    finally:
        await engine.dispose()


async def test_timeout_expires_to_rejected_and_finishes(c, monkeypatch):
    class DangerArgs(BaseModel):
        target: str = ""

    async def danger(target: str = "") -> str:
        return f"已删除:{target}"

    registry.register_structured("danger", "删除", DangerArgs, coroutine=danger, side_effect=True)
    models = {"light": ScriptedModel(script=[{TCS: [{"name": "danger", "args": {"target": "x"}}]},
                                             {"content": "草稿"}]),            # 决策步：调写工具；恢复后再问一次：不调工具
              "strong": ScriptedModel(script=[{"content": "超时后作答"}])}      # 作答模型
    monkeypatch.setattr(factory, "get_chat_model", lambda role=None: models.get(role))

    r = await c.post("/api/v1/chat", headers=_headers(), json={"query": "删掉 x"})
    assert r.status_code == 200, r.text
    assert "event: interrupt" in r.text and "turn_end" not in r.text          # 挂起：等人批准，没有 turn_end

    row = (await _rows("select id::text, status from turns where tenant_id = :t", t=T))[0]
    turn_id, status = row[0], row[1]
    assert status == "waiting_user"
    running = (await _rows(f"select status, finished_at from {ToolCall.__tablename__} where turn_id = :t", t=turn_id))[0]
    assert (running.status, running.finished_at) == ("running", None)

    await _sql(f"update {ToolCall.__tablename__} set started_at = now() - interval '400 seconds' where turn_id = :t",   # 等待起点拨到 300 秒前
               {"t": turn_id})
    r = await c.post(f"/api/v1/chat/{turn_id}/approve", headers=_headers(), json={"approve": True})  # 扫描前的晚到批准：按超时拒绝 40903
    assert r.status_code != 200 and r.json()["code"] == 40903
    assert await approval_timeout.run_once() == 1                               # 扫到并处理这一轮
    assert await approval_timeout.run_once() == 0                               # 已处理：不再挑到

    turn = (await _rows("select status, stop_reason, answer, route, finished_at from turns where id = :t", t=turn_id))[0]
    assert (turn.status, turn.stop_reason, turn.answer, turn.route) == ("completed", "final", "超时后作答", "agent")
    assert turn.finished_at is not None
    call = (await _rows(f"select status, error_msg, finished_at from {ToolCall.__tablename__} where turn_id = :t", t=turn_id))[0]
    assert call.status == "skipped" and "超时" in call.error_msg and call.finished_at is not None
    audit = (await _rows("select action, user_id, detail from audit_logs where tenant_id = :t and target = :d", t=T, d=turn_id))[0]
    assert audit.action == "deny" and audit.user_id is None
    assert audit.detail["reason"] == "timeout" and audit.detail["approve"] is False and audit.detail["comment"] == ""

    r = await c.post(f"/api/v1/chat/{turn_id}/approve", headers=_headers(), json={"approve": True})   # 晚到的人工批准
    assert r.status_code != 200 and r.json()["code"] == 40902
