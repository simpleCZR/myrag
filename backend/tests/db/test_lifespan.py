"""进程生命周期（需要 PG 运行）：启动对账把停在 uploading 的文档重新入队，worker 用假底座处理到 indexed。"""

import asyncio
import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config.settings import get_settings
from app.core.models import factory
from app.core.queue import reset_queue
from app.lifespan import lifespan
from app.storage import get_object_store, object_key

TENANT = "ls-t1"
PARAS = [f"第 {i} 段：用于生命周期测试的一段文字。" * 3 for i in range(6)]


def _run(coro):
    return asyncio.run(coro)


async def _sql(stmt: str, params: dict, *, fetch: str | None = None):
    """fetch：None 不取值；"scalar" 取第一列；"row" 取整行。

    execute 的结果是同步对象，scalar() / first() 直接调用，不加 await。
    """
    engine = create_async_engine(get_settings().database.migration_url)
    try:
        async with engine.begin() as conn:
            res = await conn.execute(text(stmt), params)
            if fetch == "scalar":
                return res.scalar()
            if fetch == "row":
                return res.mappings().first()
    finally:
        await engine.dispose()


async def _cleanup() -> None:
    await _sql("delete from documents where tenant_id = :t", {"t": TENANT})
    await _sql("delete from knowledge_bases where tenant_id = :t", {"t": TENANT})


async def _seed(doc_id: uuid.UUID) -> None:
    kb_id = await _sql(
        "insert into knowledge_bases(id, tenant_id, name, description, embed_model_ver)"
        " values (gen_random_uuid(), :t, 'kb', '', 'fake-v1') returning id",
        {"t": TENANT}, fetch="scalar")
    await _sql(
        "insert into documents(id, tenant_id, kb_id, filename, storage_key, mime_type, size_bytes,"
        " content_hash, status, error_msg) values (:id, :t, :kb, 'a.txt', :key, 'text/plain', 1,"
        " :h, cast('uploading' as doc_status), '')",
        {"id": doc_id, "t": TENANT, "kb": kb_id, "key": object_key(TENANT, str(doc_id), "a.txt"),
         "h": uuid.uuid4().hex})


async def _scenario(doc_id: uuid.UUID) -> None:
    await get_object_store().put(object_key(TENANT, str(doc_id), "a.txt"),
                                 ("\n\n".join(PARAS)).encode("utf-8"))
    async with lifespan(None):
        row = None
        for _ in range(100):                         # 最多等 20 秒
            row = await _sql("select status::text, error_msg from documents where id = :id",
                              {"id": doc_id}, fetch="row")
            if row["status"] == "indexed":
                break
            await asyncio.sleep(0.2)
        # 失败原因直接带进断言信息，不用再去库里查
        assert row["status"] == "indexed", f"{row['status']}: {row['error_msg']}"
    n = await _sql("select count(*) from chunks where doc_id = :id", {"id": doc_id}, fetch="scalar")
    assert n > 0, "状态回到 indexed，但 chunks 没有写入"


def test_startup_reconcile_and_worker_reach_indexed(tmp_path, monkeypatch):
    # 对象存储指到临时目录；否则会写到配置里的 /data/objects
    monkeypatch.setenv("CONFIG_ENV_storage__local_root", str(tmp_path / "objects"))
    monkeypatch.setenv("CONFIG_ENV_queue__backend", "local")   # 本测试验证的是进程内队列下的启动对账
    get_settings.cache_clear()
    get_object_store.cache_clear()
    factory.reset_for_test()
    reset_queue()
    try:
        _run(_cleanup())
        doc_id = uuid.uuid4()
        _run(_seed(doc_id))
        _run(_scenario(doc_id))
    finally:
        _run(_cleanup())
        get_settings.cache_clear()                  # 恢复成不带临时目录的配置
        get_object_store.cache_clear()
        factory.reset_for_test()
        reset_queue()
