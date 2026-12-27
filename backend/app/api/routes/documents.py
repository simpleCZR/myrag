"""文档上传（§3.2）：POST /api/v1/documents，multipart 表单：file、kb_id、force。

检查顺序固定，便宜的在前：角色 → 知识库归属 → 解析器 → 向量模型版本 → 类型 → 大小。
前四项不过时文件还没开始读。
"""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from pydantic import BaseModel

from app.api.deps import get_principal, kb_owned, require_roles, user_uuid
from app.api.errors import ApiError, ApiResponse
from app.api.security import Principal
from app.core.config.constants import ErrorCode
from app.core.config.settings import get_settings
from app.core.db.models import DocStatus, Document
from app.core.models import factory
from app.core.queue import QueueClosed, QueueFull, get_queue
from app.core.services import documents as doc_service
from app.core.services import kb as kb_service
from app.storage import get_object_store
from datetime import datetime
from app.core.db import session_scope

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

READ_CHUNK = 1024 * 1024


class UploadResult(BaseModel):
    doc_id: str
    kb_id: str
    filename: str
    size_bytes: int
    content_hash: str
    status: str
    rebuilt: bool          # true：force 命中已有文档并触发了重建，doc_id 是旧文档的


async def _read(file: UploadFile, max_mb: int) -> tuple[bytes, str]:
    """边读边算 sha256，同时盯大小：超过上限立刻停，不把整个超限文件读进内存。"""
    limit = max_mb * READ_CHUNK
    digest = hashlib.sha256()
    buf = bytearray()
    while chunk := await file.read(READ_CHUNK):
        digest.update(chunk)
        buf.extend(chunk)
        if len(buf) > limit:
            raise ApiError(ErrorCode.UNSUPPORTED_FILE, f"文件超过大小上限 {max_mb} MB")
    if not buf:
        raise ApiError(ErrorCode.UNSUPPORTED_FILE, "文件是空的")
    return bytes(buf), digest.hexdigest()


@router.post("", response_model=ApiResponse)
async def upload_document(
    file: UploadFile = File(...),
    kb_id: uuid.UUID = Form(...),
    force: bool = Form(False),
    principal: Principal = Depends(require_roles("admin", "member")),
) -> ApiResponse:
    _, _, kb_model_ver = await kb_owned(kb_id)          # 别的租户的库：40401
    if factory.get_loader() is None:
        raise ApiError(ErrorCode.DEPENDENCY_UNAVAILABLE, "解析器未配置，暂时不能上传")
    try:
        if kb_model_ver != kb_service.current_embed_model_ver():
            raise ApiError(ErrorCode.BAD_PARAM, "知识库固化的向量模型版本与当前不一致，不能上传",
                           data={"field": "kb_id"})
    except kb_service.EmbeddingNotConfigured as e:
        raise ApiError(ErrorCode.DEPENDENCY_UNAVAILABLE, "向量模型未配置，暂时不能上传") from e

    cfg = get_settings().upload
    filename = Path(file.filename or "").name.strip()   # 只留文件名，丢掉浏览器可能带来的路径
    if not filename:
        raise ApiError(ErrorCode.BAD_PARAM, "文件名不能为空")
    if len(filename) > 512:
        raise ApiError(ErrorCode.BAD_PARAM, "文件名过长")
    suffix = Path(filename).suffix.lower()
    if suffix not in cfg.allowed_exts:
        raise ApiError(ErrorCode.UNSUPPORTED_FILE, f"不支持的文件类型: {suffix or '无扩展名'}",
                       data={"allowed": list(cfg.allowed_exts)})
    data, content_hash = await _read(file, cfg.max_mb)

    try:
        info = await doc_service.upload_document(
            principal.tenant_id, kb_id=kb_id, filename=filename,
            mime_type=(file.content_type or "application/octet-stream")[:128],
            data=data, content_hash=content_hash, force=force,
            store=get_object_store(), queue=get_queue())
    except doc_service.DuplicateDocument as e:
        raise ApiError(ErrorCode.DUPLICATE_CONTENT, "同一知识库内已有内容相同的文档",
                       data={"doc_id": str(e.doc_id), "kb_id": str(kb_id)}) from e
    except QueueFull as e:
        raise ApiError(ErrorCode.RATE_LIMITED, "处理队列已满，请稍后重试") from e
    except QueueClosed as e:
        raise ApiError(ErrorCode.DEPENDENCY_UNAVAILABLE, "服务正在关闭，请稍后重试") from e
    await file.close()
    return ApiResponse(data=UploadResult(doc_id=info["doc_id"], kb_id=str(kb_id), filename=filename,
                                        size_bytes=len(data), content_hash=content_hash,
                                        status=DocStatus.uploading.value, rebuilt=info["rebuilt"]).model_dump())

@router.delete("/{doc_id}", response_model=ApiResponse)
async def delete_document(doc_id: uuid.UUID,
                          principal: Principal = Depends(require_roles("admin", "member"))) -> ApiResponse:
    """删文档（§3.5）：快照入回收站、清派生数据、硬删本行。failures 里是没清掉的步骤。"""
    try:
        result = await doc_service.delete_document(principal.tenant_id, doc_id,
                                                   deleted_by=user_uuid(principal), store=get_object_store())
    except doc_service.DocNotFound:
        raise ApiError(ErrorCode.NOT_FOUND, f"文档不存在: {doc_id}")
    except doc_service.DocInFlight as e:
        raise ApiError(ErrorCode.DUPLICATE_CONTENT, "文档正在处理中，完成后再删除",
                       data={"doc_id": str(doc_id), "status": e.status.value})
    return ApiResponse(data=result)

class DocSummary(BaseModel):
    doc_id: str
    kb_id: str
    filename: str
    status: str
    size_bytes: int
    content_hash: str
    failed_count: int
    created_at: datetime
    updated_at: datetime

def _summary(doc) -> dict:
    return DocSummary(doc_id=str(doc.id), kb_id=str(doc.kb_id), filename=doc.filename,
                      status=doc.status.value, size_bytes=doc.size_bytes,
                      content_hash=doc.content_hash, failed_count=len(doc.failed_items or []),
                      created_at=doc.created_at, updated_at=doc.updated_at).model_dump(mode="json")

@router.get("", response_model=ApiResponse)
async def list_documents(kb_id: uuid.UUID | None = Query(None),
                         status: DocStatus | None = Query(None),
                         page: int = Query(1, ge=1),
                         page_size: int = Query(20, ge=1, le=100),
                         principal: Principal = Depends(get_principal)) -> ApiResponse:
    """文档列表：任何已登录角色。按库过滤时库必须属于本租户，别的租户的库 40401。"""
    if kb_id is not None:
        await kb_owned(kb_id)
    async with session_scope(principal.tenant_id) as session:
        rows, total = await doc_service.list_documents(session, kb_id=kb_id, status=status,
                                                       limit=page_size, offset=(page - 1) * page_size)
        items = [_summary(d) for d in rows]
    return ApiResponse(data={"items": items, "total": total, "page": page, "page_size": page_size})

@router.get("/{doc_id}", response_model=ApiResponse)
async def get_document(doc_id: uuid.UUID, principal: Principal = Depends(get_principal)) -> ApiResponse:
    """文档详情：状态机状态、failed_items、错误信息。任何已登录角色。"""
    async with session_scope(principal.tenant_id) as session:
        doc = await doc_service.get_document(session, doc_id)
        if doc is None:                       # RLS：别的租户的文档查不到
            raise ApiError(ErrorCode.NOT_FOUND, f"文档不存在: {doc_id}")
        data = {**_summary(doc), "mime_type": doc.mime_type, "error_msg": doc.error_msg,
                "failed_items": list(doc.failed_items or [])}
    return ApiResponse(data=data)
