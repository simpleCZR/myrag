"""对象存储出口。业务代码只认 ObjectStore 与 get_object_store()（红线 23）。"""
from functools import lru_cache

from app.core.config.settings import StorageConfig, get_settings
from app.storage.base import ObjectNotFound, ObjectStore
from app.storage.local import LocalObjectStore, object_key


def build_object_store(cfg: StorageConfig) -> ObjectStore:
    if cfg.backend == "local":
        return LocalObjectStore(cfg.local_root)
    raise NotImplementedError(f"storage backend 未实现: {cfg.backend}")   # minio / s3 随集群档


@lru_cache(maxsize=1)
def get_object_store() -> ObjectStore:
    return build_object_store(get_settings().storage)


def reset_for_test() -> None:
    get_object_store.cache_clear()
