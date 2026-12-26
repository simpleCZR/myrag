"""对象存储抽象（§3.2 数据层）。业务代码只认 ObjectStore，不暴露 local / minio / s3 类型。"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


class ObjectNotFound(KeyError):
    """原件不存在。读取缺件是异常，不返回空字节（宁可报错，不静默降级）。"""


@runtime_checkable
class ObjectStore(Protocol):
    async def put(self, key: str, data: bytes) -> int: ...      # 返回写入字节数
    async def get(self, key: str) -> bytes: ...                 # 不存在抛 ObjectNotFound
    async def delete(self, key: str) -> None: ...               # 不存在视为成功（幂等）
    async def exists(self, key: str) -> bool: ...
