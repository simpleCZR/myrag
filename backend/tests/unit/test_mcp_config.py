"""McpConfig（§3.5.8）：默认无服务器 = 零行为变化；配置形状 fail closed；只存环境变量名不存密钥。"""
import pytest
from pydantic import ValidationError

from app.core.config.settings import McpConfig, McpServerConfig, Settings


def test_default_is_off():
    s = Settings()
    assert s.mcp.servers == [] and s.mcp.max_result_chars == 20000 and s.mcp.retry_readonly == 1
    assert McpConfig().breaker_window == 10 and McpConfig().breaker_open_seconds == 60


def test_http_needs_url_and_stdio_needs_command():
    with pytest.raises(ValidationError):
        McpServerConfig(name="web", transport="http")
    with pytest.raises(ValidationError):
        McpServerConfig(name="fs", transport="stdio")


def test_shape_must_match_transport():
    with pytest.raises(ValidationError):
        McpServerConfig(name="web", transport="http", url="http://x/mcp", command="ls")
    with pytest.raises(ValidationError):
        McpServerConfig(name="fs", transport="stdio", command="ls", url="http://x/mcp")
    assert McpServerConfig(name="fs", transport="stdio", command="ls").token_env is None
    assert McpServerConfig(name="web", transport="http", url="http://x/mcp", token_env="WEB_TOKEN").token_env == "WEB_TOKEN"


@pytest.mark.parametrize("bad", ["Web", "1x", "a-b", "", "a" * 33])
def test_name_is_lower_snake_and_short(bad):
    with pytest.raises(ValidationError):
        McpServerConfig(name=bad, transport="stdio", command="ls")


def test_yaml_shaped_payload_validates():
    s = Settings.model_validate({"mcp": {"servers": [
        {"name": "web", "transport": "http", "url": "http://localhost/mcp", "enabled": True, "timeout_seconds": 15}]}})
    assert s.mcp.servers[0].enabled is True and s.mcp.servers[0].timeout_seconds == 15
    assert Settings.model_validate({}).mcp.servers == []
