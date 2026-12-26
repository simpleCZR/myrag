"""pytest 公共环境：先于任何 get_settings() 调用设置默认值，测试不依赖本机 shell。"""

import os

os.environ.setdefault("JWT_SECRET", "unit-test-only-secret-not-for-deployment")
