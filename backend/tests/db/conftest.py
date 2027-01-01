"""tests/db 需要真实 PostgreSQL。DSN 只来自环境变量 CONFIG_ENV_DATABASE__MIGRATION_URL / __URL
（由 scripts/test-env.ps1 从 deploy\.env 注入当前会话，不进仓库）。缺失时整目录跳过而不是报连接错误。"""
import os

import pytest

if not (os.environ.get("CONFIG_ENV_DATABASE__MIGRATION_URL")
           and os.environ.get("CONFIG_ENV_DATABASE__URL")):
    pytest.skip("缺少 CONFIG_ENV_DATABASE__*：先运行 scripts/test-env.ps1", allow_module_level=True)
