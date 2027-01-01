"""pytest 公共环境：先于任何 get_settings() / factory 调用设置默认值，测试不依赖本机 shell。"""

import os
from pathlib import Path

os.environ.setdefault("JWT_SECRET", "unit-test-only-secret-not-for-deployment")
os.environ.setdefault("CONFIG_ENV_DATABASE__URL", "postgresql+asyncpg://unit:unit@127.0.0.1:1/unit")  # 非占位假 DSN：settings 对占位 DSN fail closed
# 测试一律用全 fake 的模型底座：绝不下载或加载本地模型，也不读 shell 里的 MODELS_YAML
os.environ["MODELS_YAML"] = str(Path(__file__).resolve().parent / "fixtures" / "models.fake.yaml")
