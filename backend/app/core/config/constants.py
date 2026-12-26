"""全局常量：错误码 / 状态机枚举 / SSE 事件名 —— 对齐 v4.1 §3.2、§3.5"""
from enum import StrEnum


class IntEnumLike(int):
    pass

class ErrorCode(IntEnumLike):  # 占位，防循环依赖，正式值步骤2落
    pass

class DocStatus(StrEnum):
    UPLOADING = "uploading"
    PARSING = "parsing"
    INDEXING = "indexing"
    INDEXED = "indexed"
    PARTIAL = "partial"
    FAILED = "failed"
    DELETED = "deleted"


class TurnStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SSEEvent(StrEnum):
    TOKEN = "token"
    CITATION = "citation"
    TABLE_RESULT = "table_result"
    SUB_QUERY = "sub_query"
    DEGRADED = "degraded"
    TURN_END = "turn_end"
    ERROR = "error"


class Route(StrEnum):
    SEMANTIC = "semantic"
    PRECISE = "precise"
    HYBRID = "hybrid"
    TOOL = "tool"
    CHAT = "chat"
    CLARIFY = "clarify"


# 确定性 id（红线 11：hash(doc_id+位置+内容)），步骤3起使用
def deterministic_id(*parts: str) -> str:
    import hashlib
    h = hashlib.sha1("\x00".join(parts).encode()).hexdigest()
    return f"{h[:32]}"
