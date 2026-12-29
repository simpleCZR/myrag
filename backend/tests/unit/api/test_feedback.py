import types
import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.api.routes.chat import FeedbackIn
from app.core.config.constants import ErrorCode
from app.core.db.models import TurnStatus
from app.core.services import chat as chat_service


class _Res:
    def __init__(self, row): self._row = row
    def first(self): return self._row


class _Session:
    def __init__(self, row): self._row = row; self.updates = []
    async def execute(self, stmt):
        if stmt.__visit_name__ == "select":
            return _Res(self._row)
        self.updates.append(stmt)


class _Scope:
    def __init__(self, session): self._s = session
    async def __aenter__(self): return self._s
    async def __aexit__(self, *exc): return False


def _install(monkeypatch, row):
    sess = _Session(row)
    monkeypatch.setattr(chat_service, "session_scope", lambda tenant: _Scope(sess))
    return sess


@pytest.mark.parametrize("rating", ["up", "down"])
def test_feedback_in_ok(rating):
    assert FeedbackIn(rating=rating).comment is None
    assert FeedbackIn(rating=rating, comment="好").comment == "好"


@pytest.mark.parametrize("bad", ["", "UP", "meh", "0", None])
def test_feedback_in_rejects_rating(bad):
    with pytest.raises(ValidationError):
        FeedbackIn(rating=bad)


def test_feedback_in_rejects_long_comment():
    with pytest.raises(ValidationError):
        FeedbackIn(rating="up", comment="x" * 501)


@pytest.mark.asyncio
async def test_feedback_turn_of_other_tenant_is_404(monkeypatch):
    _install(monkeypatch, None)
    with pytest.raises(chat_service.ChatError) as ei:
        await chat_service.set_turn_feedback("t", uuid.uuid4(), rating="up")
    assert ei.value.code == ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_feedback_running_turn_rejected(monkeypatch):
    sess = _install(monkeypatch, types.SimpleNamespace(status=TurnStatus.running))
    with pytest.raises(chat_service.ChatError) as ei:
        await chat_service.set_turn_feedback("t", uuid.uuid4(), rating="down")
    assert ei.value.code == ErrorCode.BAD_PARAM and not sess.updates


@pytest.mark.asyncio
async def test_feedback_overwrites(monkeypatch):
    sess = _install(monkeypatch, types.SimpleNamespace(status=TurnStatus.completed))
    tid = uuid.uuid4(); uid = uuid.uuid4()
    fb = await chat_service.set_turn_feedback("t", tid, rating="up", comment="a", user_id=uid)
    assert fb["rating"] == "up" and fb["user_id"] == str(uid) and fb["at"]
    fb2 = await chat_service.set_turn_feedback("t", tid, rating="down")
    assert fb2["rating"] == "down" and fb2["comment"] is None and fb2["user_id"] is None
    params = [st.compile().params for st in sess.updates]
    assert len(params) == 2 and params[-1]["feedback"]["rating"] == "down"
    assert all(st.compile().params["id_1"] == tid for st in sess.updates)
