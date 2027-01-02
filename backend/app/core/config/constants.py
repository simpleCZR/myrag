"""全局常量：错误码 / SSE 事件名 / 检索路标签。带持久化值的枚举只在 db.models 定义一份，业务代码从那里导入。"""

from enum import StrEnum

class IntEnumLike(int):
    pass


class SSEEvent(StrEnum):
    TOKEN = "token"
    CITATION = "citation"
    TABLE_RESULT = "table_result"
    SUB_QUERY = "sub_query"
    DEGRADED = "degraded"
    TURN_END = "turn_end"
    ERROR = "error"
    STEP = "step"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    INTERRUPT = "interrupt"

class RetrievalRoute(StrEnum):     # 检索层的三路；意图层的 rag/structured/agent/chitchat/clarify 在 models.TurnRoute
    SEMANTIC = "semantic"
    PRECISE = "precise"
    HYBRID = "hybrid"

class ErrorCode(IntEnumLike):
    OK = 0 # 200
    BAD_PARAM = 40001 # 400 参数校验失败
    UNSUPPORTED_FILE = 40002 # 400 文件类型/大小不支持
    UNAUTHENTICATED = 40101 # 401 未认证或 token 过期
    FORBIDDEN = 40301 # 403 越权
    NOT_FOUND = 40401 # 404
    DUPLICATE_CONTENT = 40901 # 409 冲突：content_hash 重复且未 force；删除处理中的文档，或非空且含处理中文档的知识库，或含在飞轮次的会话
    NOT_AWAITING_APPROVAL = 40902
    APPROVAL_TIMEOUT = 40903  # 409 人工批准晚于超时阈值；扫描器随后会按超时收尾
    BUDGET_EXCEEDED = 42201 # 422
    RATE_LIMITED = 42901 # 429
    RETRIEVAL_FAILED = 50001 # 500
    GENERATION_FAILED = 50002 # 500
    GPU_OOM = 50003 # 500
    AGENT_TURN_ABORTED = 50004 # 500 agent turn aborted, unrecoverable
    DEPENDENCY_UNAVAILABLE = 50301 # 503 依赖不可用且无降级路径
    INTERNAL = 50000 # 500 未归类的内部错误；补充项，细节只进日志
