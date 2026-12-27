"""知识库接口（§3.2）：建、列表、详情。三个接口都要 Bearer。

- 建：只有 admin。建库时固化向量模型版本。
- 列表和详情：任何已登录角色，包括 readonly。
- 别的租户的知识库在本租户的会话里查不到，一律按 40401 返回，不泄露它是否存在。
"""
from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from app.api.deps import get_principal, require_roles, user_uuid
from app.storage import get_object_store
from app.api.errors import ApiError, ApiResponse
from app.api.security import Principal
from app.core.config.constants import ErrorCode
from app.core.db import session_scope
from app.core.db.models import KnowledgeBase
from app.core.services import kb as kb_service

router = APIRouter(prefix="/api/v1/kb", tags=["kb"])


class KbCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=2000)


class KbItem(BaseModel):
    id: str
    name: str
    description: str
    embed_model_ver: str
    created_at: datetime


def _item(kb: KnowledgeBase) -> dict:
    return KbItem(id=str(kb.id), name=kb.name, description=kb.description,
                  embed_model_ver=kb.embed_model_ver, created_at=kb.created_at).model_dump(mode="json")


@router.post("", response_model=ApiResponse)
async def create_kb(body: KbCreate,
                    principal: Principal = Depends(require_roles("admin"))) -> ApiResponse:
    name = body.name.strip()
    if not name:
        raise ApiError(ErrorCode.BAD_PARAM, "知识库名称不能为空")
    try:
        model_ver = kb_service.current_embed_model_ver()
    except kb_service.EmbeddingNotConfigured as e:
        raise ApiError(ErrorCode.DEPENDENCY_UNAVAILABLE, "向量模型未配置，暂时不能建知识库") from e
    async with session_scope(principal.tenant_id) as session:
        try:
            kb = await kb_service.create_kb(session, name=name, description=body.description,
                                           embed_model_ver=model_ver)
        except kb_service.KbNameTaken as e:
            raise ApiError(ErrorCode.BAD_PARAM, "知识库名称已存在", data={"field": "name"}) from e
    return ApiResponse(data=_item(kb))


@router.get("", response_model=ApiResponse)
async def list_kbs(page: int = Query(1, ge=1),
                  page_size: int = Query(20, ge=1, le=100),
                  principal: Principal = Depends(get_principal)) -> ApiResponse:
    offset = (page - 1) * page_size
    async with session_scope(principal.tenant_id) as session:
        rows, total = await kb_service.list_kbs(session, limit=page_size, offset=offset)
    return ApiResponse(data={"items": [_item(kb) for kb in rows],
                             "total": total, "page": page, "page_size": page_size})


@router.get("/{kb_id}", response_model=ApiResponse)
async def get_kb(kb_id: uuid.UUID, principal: Principal = Depends(get_principal)) -> ApiResponse:
    async with session_scope(principal.tenant_id) as session:
        kb = await kb_service.get_kb(session, kb_id)
    if kb is None:
        raise ApiError(ErrorCode.NOT_FOUND, f"知识库不存在: {kb_id}")
    return ApiResponse(data=_item(kb))

@router.delete("/{kb_id}", response_model=ApiResponse)
async def delete_kb(kb_id: uuid.UUID,
                    principal: Principal = Depends(require_roles("admin"))) -> ApiResponse:
    """删知识库：库里每篇文档各留一份快照后删除，再删库行。有文档在处理中返回 40901，一篇不动。"""
    try:
        result = await kb_service.delete_kb(principal.tenant_id, kb_id,
                                           deleted_by=user_uuid(principal), store=get_object_store())
    except kb_service.KbNotFound:
        raise ApiError(ErrorCode.NOT_FOUND, f"知识库不存在: {kb_id}")
    except kb_service.KbInFlight as e:
        raise ApiError(ErrorCode.DUPLICATE_CONTENT, "知识库里有正在处理的文档，完成后再删除",
                       data={"doc_ids": e.doc_ids})
    return ApiResponse(data=result)
