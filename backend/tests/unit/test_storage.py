"""对象存储：local 实现的读写删、幂等、key 防穿越。全部用临时目录，不碰配置里的 local_root。"""

import pytest

from app.storage.base import ObjectNotFound, ObjectStore
from app.storage.local import LocalObjectStore, object_key


@pytest.fixture
def store(tmp_path) -> LocalObjectStore:
    return LocalObjectStore(tmp_path)


async def test_put_get_roundtrip_and_overwrite(store):
    key = "documents/t1/abc.txt"
    assert await store.put(key, b"v1") == 2
    assert await store.exists(key)
    assert await store.get(key) == b"v1"
    await store.put(key, b"v2")
    assert await store.get(key) == b"v2"


async def test_get_missing_raises_and_delete_is_idempotent(store):
    with pytest.raises(ObjectNotFound):
        await store.get("nope.bin")
    await store.delete("nope.bin")             # 删除不存在的 key 视为成功


async def test_no_tmp_file_left_behind(store, tmp_path):
    await store.put("a/b/c.bin", b"x")
    assert [p.name for p in (tmp_path / "a" / "b").iterdir()] == ["c.bin"]


@pytest.mark.parametrize("key", ["", "/abs", "a/../b", "a//b", "./a", "a\\b", "C:/x"])
def test_unsafe_keys_rejected(store, key):
    with pytest.raises(ValueError, match="非法存储 key"):
        store._path(key)


def test_object_key_uses_only_safe_suffix():
    assert object_key("t1", "d1", "报告.pdf") == "documents/t1/d1.pdf"
    assert object_key("t1", "d1", "a.b/c") == "documents/t1/d1"      # 路径分隔符不进后缀
    assert object_key("t1", "d1", "x.tar.gz") == "documents/t1/d1.gz"


def test_local_store_satisfies_protocol():
    assert isinstance(LocalObjectStore("."), ObjectStore)
