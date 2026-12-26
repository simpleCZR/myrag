"""队列抽象（§2.2）。api 只入队，worker 只消费，两边只认 TaskQueue。

- 队列里只放指向文档的指针 (tenant_id, doc_id)，不放文件内容：worker 从对象存储取原件。
  进程内队列重启即丢，丢失的任务由启动对账按 documents.status 重新入队（§3.4.4）。
- enqueue 失败必须向上抛：上传接口据此返回错误，不能出现“文件存了却返回成功、但没人处理”。
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class IndexJob:
    tenant_id: str
    doc_id: str

    def __post_init__(self) -> None:
        if not self.tenant_id or not self.tenant_id.strip():
            raise ValueError("IndexJob.tenant_id 不能为空")
        uuid.UUID(self.doc_id)                           # 不是合法 UUID 就进不了队列


class QueueFull(Exception):
    """有界队列已满（背压）：调用方应拒绝本次上传并提示稍后重试。"""


class QueueClosed(Exception):
    """队列已关闭：enqueue 一律拒绝；get 在取空之后抛出，worker 据此正常退出。"""


@runtime_checkable
class TaskQueue(Protocol):
    async def enqueue(self, job: IndexJob) -> None: ...   # 队满抛 QueueFull
    async def get(self) -> IndexJob: ...                 # 无任务时等待，不轮询
    async def size(self) -> int: ...
    async def close(self) -> None: ...                   # 关闭后已入队的任务仍可取出
