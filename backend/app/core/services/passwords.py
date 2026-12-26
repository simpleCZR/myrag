"""密码散列（bcrypt）。参数来自 settings.bcrypt_rounds。

bcrypt 是同步的 CPU 计算，一次约 0.2~0.3 秒；异步调用方要放到线程里（asyncio.to_thread）。
"""
from __future__ import annotations

import bcrypt

from app.core.config.settings import get_settings

MAX_PASSWORD_BYTES = 72     # bcrypt 只看前 72 字节；更长的在这里就拒绝，不悄悄截断


def hash_password(password: str, *, rounds: int | None = None) -> str:
    data = password.encode("utf-8")
    if len(data) > MAX_PASSWORD_BYTES:
        raise ValueError(f"密码不能超过 {MAX_PASSWORD_BYTES} 字节")
    return bcrypt.hashpw(data, bcrypt.gensalt(rounds=rounds or get_settings().bcrypt_rounds)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        data = password.encode("utf-8")
        if len(data) > MAX_PASSWORD_BYTES:
            return False
        return bcrypt.checkpw(data, password_hash.encode("ascii"))
    except ValueError:      # 库里的散列格式不对：当作不匹配，不向上抛
        return False


# 用户不存在时也用它算一次，让两种登录失败的耗时一样
DUMMY_HASH = bcrypt.hashpw(b"timing-equalizer", bcrypt.gensalt(rounds=4)).decode("ascii")
