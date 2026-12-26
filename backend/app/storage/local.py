"""单机档本地文件存储。写入 = 同目录临时文件 + 原子替换，读方不会读到半个文件。"""
from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

from app.storage.base import ObjectNotFound


def key_parts(key: str) -> tuple[str, ...]:
    """把 key 拆成路径段；拒绝一切能逃出 root 的写法。"""
    if not key or key.startswith("/") or "\\" in key or ":" in key:
        raise ValueError(f"非法存储 key: {key!r}")
    parts = tuple(key.split("/"))
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"非法存储 key: {key!r}")
    return parts


def object_key(tenant_id: str, doc_id: str, filename: str) -> str:
    """原件 key：documents/<tenant>/<doc_id><安全后缀>。doc_id 是 UUID，天然唯一。"""
    ext = Path(filename).suffix
    safe = "".join(ch for ch in ext if ch.isalnum() or ch == ".")[:16]
    return f"documents/{tenant_id}/{doc_id}{safe}"


class LocalObjectStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = self.root.joinpath(*key_parts(key))
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError(f"存储 key 越界: {key!r}")
        return path

    async def put(self, key: str, data: bytes) -> int:
        path = self._path(key)

        def _write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            try:
                tmp.write_bytes(data)
                os.replace(tmp, path)              # 同卷 rename，原子
            finally:
                if tmp.exists():
                    tmp.unlink()

        await asyncio.to_thread(_write)            # 文件 I/O 不阻塞事件循环（红线 7-1）
        return len(data)

    async def get(self, key: str) -> bytes:
        path = self._path(key)
        try:
            return await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError as e:
            raise ObjectNotFound(key) from e

    async def delete(self, key: str) -> None:
        path = self._path(key)

        def _delete() -> None:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        await asyncio.to_thread(_delete)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._path(key).is_file)
