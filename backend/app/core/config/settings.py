from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, Field

from .yaml_loader import load_profile


INSECURE_JWT_SECRETS = {"", "change-me"}

def _check_jwt_secret(secret: str, profile: str) -> None:
    """JWT_SECRET 只来自环境变量。空或占位值一律拒绝启动（fail closed，dev.yaml 也是共享集群）。"""
    if secret.strip() not in INSECURE_JWT_SECRETS:
        return
    raise RuntimeError(
        f"JWT_SECRET is empty or still 'change-me' (profile={profile}); generate one with "
        'python -c "import secrets; print(secrets.token_urlsafe(32))"'
    )


class DegradeMatrix(BaseModel):
    """第一层降级开关（5-1，红线 18：未配即降级）。粒度收敛为能力域：
    vision（图一条线）/ tables（表一条线）/ query_rewrite（改写一条线）。
    rerank 无开关：models.yaml 未配 reranker 即自动用 RRF 序。"""
    enable_vision: bool = False
    enable_tables: bool = False
    enable_query_rewrite: bool = False
    enable_gpu: bool = False          # 硬件能力开关（无直通→CPU 慢速档），保留

class DatabaseConfig(BaseModel):
    url: str = "postgresql+asyncpg://rag:rag@localhost:5432/ragdb"
    migration_url: str | None = None
    pool_size: int = 5                    # 单机档小池
    max_overflow: int = 5


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    semantic_cache_enabled: bool = True   # Text2SQL 禁用语义缓存（§3.4.5）


class StorageConfig(BaseModel):
    backend: Literal["local", "minio", "s3"] = "local"
    local_root: str = "/data/objects"
    minio_endpoint: str | None = None
    s3_bucket: str | None = None


class ChromaConfig(BaseModel):
    mode: Literal["embedded", "server"] = "embedded"
    persist_dir: str = "/data/chroma"
    server_url: str | None = None

class LoggingConfig(BaseModel):
    """应用日志（§2.1 的 logging 中间件）。只写标准输出，由容器或服务管理器收走。"""
    level: Literal["debug", "info", "warning", "error"] = "info"
    fmt: Literal["console", "json"] = "console"        # console 给人看；配了日志采集时换 json

class QueueConfig(BaseModel):
    backend: Literal["local", "redis"] = "local"
    maxsize: int = Field(1000, ge=1)       # 有界：队列堆积到上限时拒绝新上传，而不是吃光内存

    # 定时对账（§3.4.4）
    reconcile_interval_seconds: int = Field(300, ge=10)    # 多久跑一次
    reconcile_stuck_minutes: int = Field(30, ge=1)         # 停在中间状态多久没更新算卡住
    reconcile_lock_ttl_seconds: int = Field(60, ge=5)      # redis 后端下对账锁的持有上限


class GPUConfig(BaseModel):
    """§3.4.7：单机信号量=1；集群档改 = 卡数"""
    enabled: bool = False
    semaphore_limit: int = 1
    unload_idle_minutes: int = 30
    enable_local_vlm: bool = False        # 本地 VLM 与常驻 embedding 互斥（红线 22）


class RuntimeProfile(BaseModel):
    """单机/集群资源档（红线 21：差异只在这里）"""
    api_workers: int = 1
    worker_replicas: int = 1
    qps_target: int = 20

class RetrievalConfig(BaseModel):
    """混合检索参数（RRF 融合 + rerank 门控）。写入侧与读取侧共用的只有 fts_lang_config。"""
    vector_top_k: int = Field(20, ge=1)          # 向量路取前 N
    fts_top_k: int = Field(20, ge=1)             # FTS 路取前 N
    rrf_k: int = Field(60, ge=1)                 # RRF 常数：越大两路名次越平均
    rerank_pool: int = Field(30, ge=1)           # 送进 reranker 的候选上限（控成本）
    final_top_k: int = Field(8, ge=1)            # 最终返回条数
    enable_rerank: bool = True                    # 默认开 rerank；请求级可覆盖
    enable_grader: bool = False # 检索纠错（1-10）：多一次模型调用，评测证明收益再开
    fts_lang_config: str = "simple"               # 必须与建 FTS 索引的 to_tsvector 配置一致
    fts_segmenter: Literal["jieba", "none"] = "jieba"     # "none" = 不分词，查询走 websearch_to_tsquery
    fts_idf: bool = True # 9.5 B 片：FTS 池内按 idf 重排（IdfFtsSearch）；默认开（2026-12-30 翻开），§8 五次评测 gate 全过；fts_segmenter 非 jieba 时无效

class UploadConfig(BaseModel):
    """上传约束（§3.2 的 40002）。白名单是解析器能处理的扩展名，换解析器时跟着改。"""
    max_mb: int = Field(20, ge=1)
    allowed_exts: tuple[str, ...] = (".txt", ".md", ".markdown", ".text")

class AgentHITLConfig(BaseModel):
    """人在回路（9-3，红线 27）。enabled=False 时写类工具一律按拒绝处理，不放行。"""
    enabled: bool = True
    timeout_seconds: int = 300 # 等待批准的上限，超时按拒绝
    scan_interval_seconds: int = Field(60, ge=5)  # 超时扫描间隔；最坏延迟 = 超时 + 本值

class AgentConfig(BaseModel):
    """Agent 运行参数（§3.5.3，红线 26）。四道循环边界至少一道生效，触顶强制收尾。"""
    max_steps: int = Field(5, ge=1) # 一次工具往返计 1 步
    node_timeout_seconds: int = 30 # 单节点超时
    turn_timeout_seconds: int = 120 # 一轮的墙钟上限
    llm_max_concurrency: int = Field(4, ge=1) # LLM 并发闸（§2.5.2）
    max_turn_tokens: int = Field(20000, ge=1000)    # 一轮 token 预算（红线 26 第四道）：进+出累计触顶即强制收尾，不调 finalize
    turn_budget_flag: str = "token_budget"          # degraded_flags / turns.degraded 里的标签
    decision_model: Literal["light", "strong"] = "light"   # 3.5.1: role driving every agent_node step
    answer_model: Literal["light", "strong"] = "strong"    # 3.5.1: role used only for the final answer
    checkpoint_retention_days: int = 7 # 已结束轮次的 checkpoint 保留期
    checkpoint_cleanup_interval_seconds: int = Field(600, ge=60)   # 保留期清扫多久跑一次（checkpoint_cleanup_loop）
    hitl: AgentHITLConfig = AgentHITLConfig()

    @property
    def recursion_limit(self) -> int:
        """LangGraph recursion limit (3.5.3): one step may run agent + approve + tool, plus 6 for session/finalize/memory."""
        return 3 * self.max_steps + 6

class ToolsConfig(BaseModel):
    """工具权限矩阵（§3.5.4）：工具名 → 允许角色；没登记的工具对所有登录用户开放。"""
    acl: dict[str, list[str]] = Field(default_factory=dict)

class Settings(BaseModel):
    profile: str = "single_laptop"
    jwt_secret: str = ""
    jwt_expire_minutes: int = 120
    jwt_refresh_expire_minutes: int = 60 * 24 * 14   # refresh token 14 天；不落库，过期即作废
    bcrypt_rounds: int = 12
    trace_retention_days: int = 30        # 附录A
    recycle_days: int = 7                 # 回收站保留期
    database: DatabaseConfig = DatabaseConfig()
    redis: RedisConfig = RedisConfig()
    storage: StorageConfig = StorageConfig()
    chroma: ChromaConfig = ChromaConfig()
    queue: QueueConfig = QueueConfig()
    logging: LoggingConfig = LoggingConfig()
    upload: UploadConfig = UploadConfig()
    gpu: GPUConfig = GPUConfig()
    runtime: RuntimeProfile = RuntimeProfile()
    degrade: DegradeMatrix = DegradeMatrix()
    agent: AgentConfig = AgentConfig()
    tools: ToolsConfig = ToolsConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    raw: dict[str, Any] = Field(default_factory=dict, exclude=True)

    @property
    def is_single_machine(self) -> bool:
        return self.profile == "single_laptop"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data = load_profile()
    data["profile"] = data.get("profile", os.environ.get("CONFIG_PROFILE", "single_laptop"))
    s = Settings(**{k: v for k, v in data.items() if k != "models"})
    s.jwt_secret = os.environ.get("JWT_SECRET", s.jwt_secret)
    _check_jwt_secret(s.jwt_secret, s.profile)
    return s
