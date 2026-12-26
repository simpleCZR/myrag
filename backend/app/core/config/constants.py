"""全局常量：错误码 / 进程内状态 / SSE 事件名 / 检索路标签。带持久化值的枚举只在 db.models 定义一份，业务代码从那里导入。"""
from enum import StrEnum


class IntEnumLike(int):
    pass

class ErrorCode(IntEnumLike):  # 占位，防循环依赖，正式值步骤2落
    pass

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

