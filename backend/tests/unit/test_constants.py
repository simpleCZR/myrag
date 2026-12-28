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
