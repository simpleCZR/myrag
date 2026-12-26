"""入库 worker：从队列取任务 → DocumentIndexer.index。

- 顺序消费：单机档一次处理一篇，模型侧的串行已由 GPU 信号量保证，这里不再并发。
- 任务内部的失败（解析、写入）已由 indexer 落到 documents.status，worker 不重试、不重新入队。
- 任务之外的异常（数据库断连等）记日志后继续取下一个，不让 worker 退出。
- 被取消时立即退出；正在处理的文档会停在中间状态，由启动对账重新入队。
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from app.core.queue.base import IndexJob, QueueClosed, TaskQueue

logger = logging.getLogger(__name__)

IndexFn = Callable[[str, str], Awaitable[object]]      # (doc_id, tenant_id)


class IndexWorker:
    def __init__(self, queue: TaskQueue, index: IndexFn) -> None:
        self._queue = queue
        self._index = index

    async def run(self) -> None:
        """常驻。队列关闭并取空后 get 抛 QueueClosed，在这里消化并返回：这是正常退出。

        被取消时 CancelledError 不在这里捕获，直接向上传；正在处理的文档停在中间状态，
        由启动对账重新入队。
        """
        try:
            while True:
                job = await self._queue.get()
                await self.process(job)
        except QueueClosed:
            return


    async def process(self, job: IndexJob) -> object | None:
        try:
            res = await self._index(job.doc_id, job.tenant_id)
        except Exception:  # noqa: BLE001 —— worker 不能因为一个任务退出
            logger.exception("index job crashed outside indexer: doc_id=%s", job.doc_id)
            return None
        logger.info("index finished: doc_id=%s ok=%s", job.doc_id, getattr(res, "ok", None))
        return res
