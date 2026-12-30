from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger, Boolean, DateTime, Enum, ForeignKey, Index,
    Integer, String, Text, UniqueConstraint, func, Computed, CheckConstraint
)
from sqlalchemy.dialects.postgresql import JSONB, UUID, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db.base import Base
from sqlalchemy import event
from sqlalchemy.orm.attributes import get_history
from sqlalchemy.sql.elements import conv

def _uuid() -> uuid.UUID:
    return uuid.uuid4()


class DocStatus(str, enum.Enum):
    uploading = "uploading"    # 已上传，尚未开始解析
    parsing = "parsing"
    indexing = "indexing"
    indexed = "indexed"
    partial = "partial"       # 主体可检索，失败子项记在 documents.failed_items，可子项级重放
    failed = "failed"
    # 注意：没有 deleted。删除 = 快照入 recycle + 硬删本行



class ChunkType(str, enum.Enum):
    text = "text"
    table = "table"
    image_ref = "image_ref"    # 图片引用：PG 存 bbox+caption，视觉向量在 chroma


class TurnRoute(str, enum.Enum):
    # 这是意图层的值。检索层 semantic / precise / hybrid 由 classify_route 产生，不存这里。
    rag = "rag"                # 1-1 知识问答
    structured = "structured"  # 1-2 精确数据
    agent = "agent"            # 1-3 执行类
    chitchat = "chitchat"
    clarify = "clarify"        # 需用户澄清意图


class ToolCallStatus(str, enum.Enum):
    running = "running"
    ok = "ok"
    failed = "failed"
    skipped = "skipped"


class TurnStatus(str, enum.Enum):
    running = "running"
    waiting_user = "waiting_user" # 人在回路：等人批准写工具（9-3）；超时回 running 并记拒绝
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class StopReason(str, enum.Enum):
    final = "final" # 模型自己收尾
    forced = "forced" # 触顶强制收尾，不是故障、不记 degraded
    interrupted = "interrupted" # 写工具等人批准，轮次挂起
    failed = "failed"
    cancelled = "cancelled"

def _tenant_not_empty() -> CheckConstraint:
    """与迁移 b7e2c4d81a90 的库端约束同名，保持 ORM 元数据与库一致。"""
    return CheckConstraint("tenant_id <> ''", name=conv("chk_tenant_id_not_empty"))

# ───────────────────────── 1. users ─────────────────────────
class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)          # RLS key
    username: Mapped[str] = mapped_column(
        String(128), unique=True)   # 全局账号体系：用户名全局唯一，租户只隔离数据
    password_hash: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(32), default="member")         # admin/member/readonly
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (_tenant_not_empty(),)

# ──────────────────── 2. knowledge_bases ────────────────────
class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(128))
    description: Mapped[str] = mapped_column(Text, default="")
    embed_model_ver: Mapped[str] = mapped_column(String(64))     # ★建库即固化 model_ver（红线 10）
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("tenant_id", "name"), _tenant_not_empty())

    documents = relationship("Document", back_populates="kb", lazy="raise")


# ───────────────────────── 3. documents ─────────────────────
class Document(Base):
    __tablename__ = "documents"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    kb_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(512))
    storage_key: Mapped[str] = mapped_column(String(1024))       # 对象存储 key（local: 相对路径）
    mime_type: Mapped[str] = mapped_column(String(128))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)   # sha256，去重
    status: Mapped[DocStatus] = mapped_column(Enum(DocStatus, name="doc_status"), default=DocStatus.uploading)
    error_msg: Mapped[str] = mapped_column(Text, default="")
    failed_items: Mapped[list] = mapped_column(JSONB, default=list)   # [{type, id, reason, retry_count}]

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    __table_args__ = (_tenant_not_empty(),)

    kb = relationship("KnowledgeBase", back_populates="documents", lazy="raise")
    chunks = relationship("Chunk", back_populates="doc", lazy="raise")


# ───────────────────────── 4. chunks ────────────────────────
class Chunk(Base):
    __tablename__ = "chunks"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)        # RLS 键
    doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    chunk_type: Mapped[ChunkType] = mapped_column(Enum(ChunkType, name="chunk_type"))
    # kind：parent = 生成用上下文；child = 检索单元（进 FTS / 向量）。见迁移 a4c8e2f61d73。
    kind: Mapped[str] = mapped_column(String(16), default="child")
    seq: Mapped[int] = mapped_column(Integer)                    # 同一文档、同一 kind 内的顺序
    parent_seq: Mapped[int | None] = mapped_column(Integer)      # 子块指向父块的 seq
    content: Mapped[str] = mapped_column(Text)                   # 文本内容 / 表格 markdown 化
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    page_no: Mapped[int | None] = mapped_column(Integer)          # 起始页
    page_end: Mapped[int | None] = mapped_column(Integer)         # 结束页
    text_offset: Mapped[int | None] = mapped_column(Integer)       # 在规范化全文中的 [start, end)
    text_length: Mapped[int | None] = mapped_column(Integer)
    bbox: Mapped[dict | None] = mapped_column(JSONB)             # 表格/图片定位框
    metadata_: Mapped[dict] = mapped_column("metadata", JSONB, default=dict)  # header_path、placeholders 等
    # 向量本体在 chroma：collection = rag_{model_ver}，id = chunks.id，过滤靠 documents.kb_id
    vector_id: Mapped[str | None] = mapped_column(String(128), index=True)
    # 全文检索（jieba 预分词）。header_seg 来自 metadata.header_path，content_seg 来自 content，
    # 由 before_insert/before_update 监听器派生。tsv 是 PG 生成列：标题词标 A、正文词标 B，
    # ts_rank_cd 的默认权重 {D 0.1, C 0.2, B 0.4, A 1.0} 下标题词是正文词的 2.5 倍。父块恒为空向量。
    # 仅 fts.py 的裸 SQL 读它。表达式必须与迁移里的 setweight 表达式一致。
    header_seg: Mapped[str | None] = mapped_column(Text)
    content_seg: Mapped[str | None] = mapped_column(Text)
    tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed("CASE WHEN kind = 'child' THEN"
                 " setweight(to_tsvector('simple', coalesce(header_seg, '')), 'A')"
                 " || setweight(to_tsvector('simple', coalesce(content_seg, '')), 'B')"
                 " ELSE '' END",
                 persisted=True),
        deferred=True)

    __table_args__ = (
        UniqueConstraint("doc_id", "kind", "seq", name="uq_chunks_doc_kind_seq"),
        CheckConstraint("kind IN ('parent', 'child')", name=conv("chk_chunks_kind")),
        Index("ix_chunks_tenant_type", "tenant_id", "chunk_type"),
        Index("ix_chunks_doc_parent", "doc_id", "parent_seq"),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        _tenant_not_empty(),
    )

    doc = relationship("Document", back_populates="chunks", lazy="raise")

class FtsDfStat(Base):
    """每租户 df 物化（a′，§9.4）。只由 rag/df_stats.py 读写；stale-while-revalidate 的标记位。

    一租户一行：df = 词元 → 含该词元的子块数（ts_stat 的 ndistinct；标题词也在内，打分是否计入见 §9.6）。
    RLS 在迁移里（同 b7e2c4d81a90）；这里只对齐列与非空约束，与迁移文件互为对账。
    """

    __tablename__ = "fts_df_stats"
    __table_args__ = (
        _tenant_not_empty(),
    )

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ndoc_total: Mapped[int] = mapped_column(Integer, nullable=False)
    df: Mapped[dict] = mapped_column(JSONB, nullable=False)
    built_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    stale: Mapped[bool] = mapped_column(Boolean, server_default="false", nullable=False)


# ───────────────────────── 5. sessions ──────────────────────
# 会话三层模型：session → turn → tool_calls；agent 任务横挂在 session 之上
class ChatSession(Base):
    __tablename__ = "sessions"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True)   # 归属记录：删用户不删会话
    title: Mapped[str] = mapped_column(String(256), default="新会话")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (_tenant_not_empty(),)

    turns = relationship("Turn", back_populates="session", lazy="raise")


# ───────────────────────── 6. turns ─────────────────────────
class Turn(Base):
    __tablename__ = "turns"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer)                    # 会话内轮次序号
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text, default="")
    route: Mapped[TurnRoute | None] = mapped_column(Enum(TurnRoute, name="turn_route"))
    status: Mapped[TurnStatus] = mapped_column(
        Enum(TurnStatus, name="turn_status"), default=TurnStatus.running)
    prompt_ver: Mapped[str | None] = mapped_column(String(64)) # 当轮提示词版本（红线 29）
    feedback: Mapped[dict | None] = mapped_column(JSONB) # {rating: up|down, comment?}（10-1）
    stop_reason: Mapped[StopReason | None] = mapped_column(Enum(StopReason, name="turn_stop_reason"))
    finished_at: Mapped[datetime | None]
    degraded: Mapped[dict] = mapped_column(JSONB, default=dict)  # 本轮实际降级项（回放用）
    citations: Mapped[list] = mapped_column(JSONB, default=list) # [{chunk_id, doc_id, page, section?}]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("session_id", "seq"), _tenant_not_empty())

    session = relationship("ChatSession", back_populates="turns", lazy="raise")
    tool_calls = relationship("ToolCall", back_populates="turn", lazy="raise")


# ───────────────────── 7. tool_calls ────────────────────────
class ToolCall(Base):
    __tablename__ = "tool_calls"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    turn_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("turns.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    tool_name: Mapped[str] = mapped_column(String(128))
    args: Mapped[dict] = mapped_column(JSONB, default=dict)
    result: Mapped[dict | None] = mapped_column(JSONB)
    status: Mapped[ToolCallStatus] = mapped_column(
        Enum(ToolCallStatus, name="tool_call_status"), default=ToolCallStatus.running)
    error_msg: Mapped[str] = mapped_column(Text, default="")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("turn_id", "seq"), _tenant_not_empty())

    turn = relationship("Turn", back_populates="tool_calls", lazy="raise")


class MemoryScope(str, enum.Enum):
    user = "user" # 跟人走，跨会话
    session = "session" # 跟会话走
    kb = "kb" # 跟知识库走


class MemoryKind(str, enum.Enum):
    fact = "fact"
    preference = "preference"
    summary = "summary"


def _scope_columns_consistent() -> CheckConstraint:
    """scope 决定哪一列非空；与迁移 e7c3a91b5d24 的库端约束同名。"""
    return CheckConstraint(
        "(scope = 'user' AND session_id IS NULL AND kb_id IS NULL) OR "
        "(scope = 'session' AND session_id IS NOT NULL AND kb_id IS NULL) OR "
        "(scope = 'kb' AND session_id IS NULL AND kb_id IS NOT NULL)",
        name=conv("chk_memories_scope"))


class Memory(Base):
    """长期记忆（6-5，D7）：自建表、受 RLS，不用 LangGraph BaseStore。
    session_node 按 user 召回，memory_node 抽取新事实；读写排在阶段 4。"""
    __tablename__ = "memories"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    scope: Mapped[MemoryScope] = mapped_column(Enum(MemoryScope, name="memory_scope"))
    kind: Mapped[MemoryKind] = mapped_column(Enum(MemoryKind, name="memory_kind"))
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    session_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    kb_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("knowledge_bases.id", ondelete="CASCADE"))
    source_turn_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("turns.id", ondelete="SET NULL"), index=True) # 删轮保留记忆，只是失去出处
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (_scope_columns_consistent(), _tenant_not_empty())


# ───────────────────────── 8. traces ────────────────────────
# trace 保留期由 reconcile_loop._purge_traces → recycle.purge_traces 按 settings.trace_retention_days 删（仓库内实现，不依赖外部清理任务）；本表只管写入
class Trace(Base):
    __tablename__ = "traces"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    turn_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("turns.id", ondelete="SET NULL"), index=True)     # 删 turn 保留 trace
    trace_id: Mapped[str] = mapped_column(String(64), index=True)    # 贯穿一次请求
    span_name: Mapped[str] = mapped_column(String(128))              # e.g. rewrite / retrieve / rerank
    span_data: Mapped[dict] = mapped_column(JSONB)                   # 耗时/入参摘要/命中数
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (_tenant_not_empty(),)


# ───────────────────── 9. schema_registry ───────────────────
# 1-2 精确数据路由：注册业务表元信息，供 NL2SQL 用
class SchemaRegistry(Base):
    __tablename__ = "schema_registry"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    table_name: Mapped[str] = mapped_column(String(128))
    dsn_alias: Mapped[str] = mapped_column(String(64))               # 引用 settings.database.business_dsns 别名
    owner_dept: Mapped[str] = mapped_column(String(128), default="")  # ★部门级权限校验用
    columns: Mapped[list] = mapped_column(JSONB)                     # [{name, type, comment}]
    row_count_approx: Mapped[int] = mapped_column(BigInteger, default=0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)

    __table_args__ = (UniqueConstraint("tenant_id", "table_name", "dsn_alias"), _tenant_not_empty())


# ───────────────────────── 10. audit_logs ───────────────────
class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[BigInteger] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"))                 # 审计留痕，删用户置空
    action: Mapped[str] = mapped_column(String(64))                  # login/upload/delete/query...
    target: Mapped[str] = mapped_column(String(256), default="")
    detail: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (_tenant_not_empty(),)


# ────────────────────────── 11. recycle ─────────────────────
# 回收站（唯一删除通道）：删除一律走服务层 delete_to_recycle()——
# 先把原行快照写入本表，再删原行。原表不存在"软删状态"，
# 任何查询都不需要 status != 'deleted' 之类的过滤。
class Recycle(Base):
    __tablename__ = "recycle"
    id: Mapped[BigInteger] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    source_table: Mapped[str] = mapped_column(String(64), index=True)   # documents/chunks/sessions...
    source_pk: Mapped[str] = mapped_column(String(64))
    row_snapshot: Mapped[dict] = mapped_column(JSONB)
    deleted_by: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    deleted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (_tenant_not_empty(),)

def _sync_seg(target: Chunk, is_insert: bool) -> None:
    """header_seg / content_seg 由标题路径和正文分别派生（jieba，方案 B）；与行写入同一事务。

    两列分开是为了加权：tsv 生成列把 header_seg 标 A、content_seg 标 B，标题词在排序里权重更高。
    正文、metadata（标题路径在里面）任一变化都重算；父块的 tsv 恒为空，算出来也不进索引。"""
    if not is_insert and not any(get_history(target, attr).has_changes()
                                 for attr in ("content", "metadata_")):
        return                                       # 本次没变，不重算
    from app.core.rag.segment import segment          # 延迟导入：避免 db ↔ rag 的导入环
    header = (target.metadata_ or {}).get("header_path") or ""
    target.header_seg = " ".join(segment(header)) if header else None
    target.content_seg = " ".join(segment(target.content or ""))

@event.listens_for(Chunk, "before_insert")
def _chunk_seg_insert(mapper, connection, target: Chunk) -> None:
    _sync_seg(target, True)

@event.listens_for(Chunk, "before_update")
def _chunk_seg_update(mapper, connection, target: Chunk) -> None:
    _sync_seg(target, False)


