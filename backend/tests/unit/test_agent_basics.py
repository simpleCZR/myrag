from app.core.agent import limits
from app.core.agent.prompts import load_prompt
from app.core.agent.state import AgentState


def test_prompt_has_version_and_body():
    text, version = load_prompt("agent_system")
    assert version == "1"
    assert "---" not in text and "ask_user" in text


def test_recursion_limit_lives_in_settings():
    from app.core.config.settings import AgentConfig
    assert AgentConfig(max_steps=5).recursion_limit == 21          # 3 * max_steps + 6，唯一事实源
    assert not hasattr(limits, "recursion_limit")                   # 不许出现第二个家（§1.5）


def test_finalize_on_step_cap():
    assert limits.must_finalize(4, 5) is False
    assert limits.must_finalize(5, 5) is True


def test_agent_state_covers_contract():
    """§3.5.2 列的每个字段都要在，防止有人删。"""
    required = {"turn_id", "session_id", "tenant_id", "trace_id", "query", "history",
                "context_summary", "recalled_memories", "messages", "steps", "citations",
                "table_results", "sub_queries", "degraded_flags", "token_in", "token_out",
                "prompt_ver", "stop_reason", "route", "pending_approval"}
    assert required <= set(AgentState.__annotations__)
