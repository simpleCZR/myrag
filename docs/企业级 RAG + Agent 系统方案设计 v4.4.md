# 企业级 RAG + Agent 系统方案设计 v4.4
> 相对 v4.3（v4.4，与实现到「文档管理接口」的代码对齐，改动处标 ★v4.4）：
> ① §3.5 删除已实现：先快照入回收站、再清派生数据、硬删本行；新增知识库删除（仅 admin，级联）；
> ② §3.2 接口表写实：补文档 GET 列表、GET 详情的字段与过滤；文档/知识库 DELETE 落表；40901 标注两种含义；
> ③ §2.3.1 目录树按现有代码重画（main/lifespan/services/queue/storage/models 已建）；M03/M04/M08/M09/M14 状态更新；
> ④ §3.3 补回收站表；§2.4 补删除流。
> 以下为 v4.3 的原说明：相对 v4.2（v4.3，与实现到 4-3 的代码对齐，改动处标 ★v4.3）：
> ① 错误码表补 `50000`，并按实现收紧 `40301`、`40901`、`42901`、`50301` 的含义；
> ② §3.2 知识库接口写实：建库仅 admin，列表与详情任何已登录角色，建库固化向量模型版本，重名报 `40001`；
> ③ §3.2 上传接口写实：表单字段、检查顺序、白名单与上限来自配置、队列满整单撤销；
> ④ §3.4.4 查重范围由 (tenant, hash) 收紧为 (knowledge_base, hash)：`documents.kb_id` 只指向一个库，跨库无法复用；
> ⑤ §3.1、§3.3、§3.5 的文档状态名改为 `uploading`，去掉未实现的 `deleted`、`deleted_at`、`page_count`；
> ⑥ §2.5.1 解析器接口签名按代码改；§2.3.1 注明 `constants.py` 的职责；红线 24 加例外表。
> 以下为 v4.2 的原说明：相对 v4.1（v4.2，与现有代码对齐）：
> ① 全文索引改为 `chunks.tsv` 生成列，取消 `chunk_parent` / `chunk_fts` 两张表和应用层双写；
> ② `documents` 的外键列名统一为 `kb_id`；
> ③ 向量库过滤规则按代码改写：metadata 不含 tenant_id，检索必带 kb_id，kb_id 归属必须先在 RLS 会话校验，单租户升格后置；
> ④ rerank 开关写实：`retrieval.enable_rerank` 默认开、请求级可覆盖；
> ⑤ 补 `JWT_SECRET` 启动校验、`.env` 加载说明、BM25 分词方案、架构守卫测试；
> ⑥ 目录树和模块表按现有代码更新。改动处标 ★v4.2。
> 相对 v4.0：① 修复结构性缺陷（auth 路由缺失、SSE 事件协议、全文索引同步、租户 collection 策略）；
> ② 明确主部署形态为「单机 Docker（华硕天选 6 Pro 档）」，补充 GPU 资源管理与 WSL2 约束，高可用承诺改写为可恢复性承诺，集群化平移零代码改动；
> ③ 补齐环境变量链、备份顺序、trace 保留期、子项级重放、debug 检索等完整性缺口。
> 特性编号体系沿用（1-1…10-2），全文可反查，详见附录 B。
> ⑤ §3.3 表名与列按 models.py 修正：回收站表名 recycle、schema_registry 登记的是业务库表，补 traces、audit_logs。

---

# 1. 背景与目标（Why）

## 1.1 业务背景
企业知识（文档、报告、手册、财务数据、图表）分散在多种格式中，需要一套「知识库问答 + Agent 执行」平台。核心痛点三类：
1. **纯文本 RAG 看不见图和表**：图表类信息被丢弃或 OCR 塞进文本，答非所问；
2. **精确数据问题走向量检索必错**："Q3 营收是多少"这类聚合/精确查询，语义召回-生成路径天然答不准量级；
3. **多轮对话上下文断裂**：按消息条数切窗口把一轮工具调用拦腰截断，导致指代消解失败与幻觉。

**部署定位**：实际运行形态为**单台华硕天选 6 Pro（游戏本：RTX 40/50 系独显 8~16GB VRAM、32~64GB RAM、NVMe SSD、Windows + Docker Desktop/WSL2）上的 Docker 单机部署**；但代码按分布式系统设计，保证未来平移到云上集群时**零代码改动、仅换配置文件**。

## 1.2 现状问题
| 现状 | 表现 | 量化后果 |
|---|---|---|
| 单一向量检索 | 无 BM25 关键词兜底 | 专有名词/编号类 query Recall@5 通常掉 10~20 个百分点 |
| 固定 size+overlap 切块 | 切断表格、标题、图文关联 | 图表类问题基本不可答 |
| 无幂等/级联设计 | 重跑产生重复向量、删文档留孤儿 | 向量库污染，Top-K 被垃圾挤占 |
| 单链路无降级 | 外部依赖（LLM/向量库）故障即全站不可用 | 系统故障率 ≈ 各依赖故障率之和 |
| 无评测集 | 多模态/Text2SQL 盲开 | 上线后才发现答错，无量化归因 |

## 1.3 项目目标（可量化）
| 目标 | 指标 | 达标手段 |
|---|---|---|
| 检索质量 | golden_set 上 Recall@5 ≥ 85% | 混合检索+RRF+重排+查询改写 |
| 路由准确率 | classify_route ≥ 90% | 规则+LLM 双层+评测集校准 |
| 精确数据问答 | Text2SQL 与 golden_sql 行级一致率 ≥ 95% | 三道护栏+schema linking |
| 图片可答率 | 命中图问题中"可回链+内容可引用" ≥ 80% | 四表示入库+多模态回答 |
| 延迟（单机档） | 单用户交互 P95 < 3s，首 token P95 < 2s；检索段 P99 < 1s | SSE 流式+并行召回+重排超时退回 |
| 并发（单机档） | 5~20 QPS 实测基线 + 5 并发入库（集群档仍按 200 QPS/50 并发设计） | 队列削峰+GPU 信号量串行 |
| 可靠性 | 任一外部依赖故障全量降级可用；数据不丢可恢复（RPO≤24h 快照，RTO≤10min 重启+reconcile+重放） | 两层降级+三写幂等+快照自愈 |
| 安全 | 跨租户访问拦截 100%；护栏负例拦截 100% | 五面隔离+RLS fail closed+评测强制 |
| 成本 | 单问题平均 token 消耗较基线降 ≥ 30% | 语义缓存+上下文预算+路由直达 |

## 1.4 非目标（Non-Goals）⚠️

1. **不做知识图谱/GraphRAG**：成本高收益不明，后续单独立项；
2. **不做多向量 late-interaction**（ColQwen/ColPali）：Chroma 单向量组合不承载，预留阶段换 Milvus 后评估；
3. **不做实时增量同步**（监听网盘/webhook）：更新走"上传即重入库"；
4. **不做多语言知识库**：解析/分词/embedding 按中英文优化；
5. **不做段落级权限**：权限粒度到知识库级；
6. **不做 Agent 自主多步规划（ReAct 长循环）**：固定单跳编排；
7. **不做模型训练/微调**：全部用现成模型；
8. **不做跨租户数据共享**：严格隔离无共享空间；
9. **单机档不承诺 HA**：不追求高可用，追求**可恢复性**（数据不丢+快速自愈，见附录 A）；高可用在集群档才生效。

---

# 2. 总体架构（How - 宏观）

## 2.1 架构图（分层 + 部署）
```
┌──────────────────────────── 接入层 ────────────────────────────┐
│ Nginx → Vue 3 前端（Chat/KB/Document/Session/Trace/Settings 六视图） │
└────────────────────────────────┬───────────────────────────────┘
┌──────────── 应用层（api / worker，代码无状态）─────────────────┐
│ FastAPI api：routes + middleware(auth/logging/trace_context/guardrails) │
│ 上传：校验→对象存储→enqueue→返回 doc_id（亚秒级） │
│ 问答：鉴权→chat_service→Agent图→SSE 流式回吐 │
│ worker（单机 1 个）：消费队列→indexer 三写→状态机回写；reconcile 定期回收 │
│ GPU 资源管理：全局 GPU 信号量=1（embedding/OCR/rerank 串行）+模型懒加载 │
└───────┬───────────────────────────────────────┬────────────────┘
┌───────▼──────── 数据层 ──────────────┐ ┌──────▼────── 模型服务 ──────┐
│ PostgreSQL 15（会话/trace/记忆/表格 │ │ Docling/MinerU 解析(CPU)     │
│ /全文检索/RLS 多租户兜底）           │ │ PaddleOCR / bge-m3 / reranker│
│ Chroma（单机嵌入式 / 集群服务端； │ │ →GPU（懒加载）               │
│ text/visual 双 collection， │ │ VLM caption/图答 → API        │
│ 工厂可切 Milvus，单机禁用切换） │ │ （可选本地 Qwen2.5-VL-7B）    │
│ Redis（缓存/语义缓存/限流/熔断/队列）│ │ 主 LLM + fallback_chain→API │
│ ObjectStorage（单机 storage/ 本地， │ │ CLIP·SigLIP →GPU             │
│ 可切 MinIO/S3） │ │                             │
└─────────────────────────────────────┘ └─────────────────────────────┘
```
**三条红线（7-1）**：无状态（api/worker 不持状态，全落 PG/Redis/对象存储/Chroma）；异步优先（全异步 I/O，CPU 密集的视觉/OCR/TSR 交 worker）；全链路幂等（一切写入以确定性 id 为键可安全重放）。

**部署形态（7-5，单机为主）**
| 维度 | 单机（主形态：天选 6 Pro） | 集群（演进形态） |
|---|---|---|
| 适用 | 开发验证/演示/个人与团队知识库 | 高并发/生产/多租户上云 |
| 组件 | `docker-compose.single.yml` 一键全栈；Uvicorn 1~2 worker；worker×1；Chroma 嵌入式；storage/ 本地根 | api/worker 多副本+外置 PG/Redis/MinIO+K8s/Nginx LB；Chroma 服务端或 Milvus |
| GPU | 独显直通（CUDA on WSL），模型分置+串行信号量+懒加载 | GPU 节点池/推理服务，或全部走 API |
| HA | ❌ 不承诺，✅ 可恢复性（快照+restart+reconcile 自愈） | ✅ 多副本+LB+降级链 |
| 并发基线 | 5~20 QPS | 200 QPS |
| **平移保证** | **同一套代码，仅换 compose 与 yaml 配置档**（红线 21） | |

## 2.2 技术选型（含备选对比）
**语言/框架**
| 选型 | 理由 | 备选与取舍 |
|---|---|---|
| Python 3.11+ | AI/解析/embedding 生态最全 | Go/Java：生态差距大，否 |
| FastAPI + Uvicorn | ASGI 原生异步，SSE 支持好，Pydantic 校验 | Flask（同步模型不合）、Django（过重）。**单机档用 Uvicorn 单进程 1~2 worker，不用 Gunicorn 多 worker**（Python 多进程会复制模型内存，单机纯浪费） |
| LangGraph | 图编排天然表达意图路由/条件分支，状态可回放 | 裸写状态机：不可维护；LangChain Agent：难控边界 |

**存储（关键对比）**
| 组件 | 选型 | 备选对比 |
|---|---|---|
| 向量库 | **Chroma**（主力；单机嵌入式，集群服务端）/ **Milvus**（工厂切换，仅集群档启用） | FAISS：纯库无服务化/无过滤/不持久，否；pgvector：HNSW 性能与过滤弱、行组向量拖垮主库；Milvus：分布式强但运维重——单机禁用 |
| 主库 | **PostgreSQL 15**：一库多职；tsvector+jieba 承载 BM25 不引新组件；RLS 承载多租户兜底。单机调优：shared_buffers=512MB、work_mem=32MB（按 32GB 机器） | MySQL：无 RLS/中文全文弱；MongoDB：事务与关系约束弱 |
| 缓存/队列 | **Redis**：语义缓存+限流+熔断状态+队列 broker 一件套（单机保留，小内存实例） | RabbitMQ/Kafka：为削峰单独引 MQ 不值 |
| 对象存储 | ObjectStorage 抽象（local/MinIO/S3；单机 `storage/` 本地根） | 直接落盘不可，必须抽象保平移 |
| 队列抽象 | LocalQueue/RedisQueue 双实现，接口一致（单机可用进程内 LocalQueue 进一步省资源） | — |

**多模态模型（含 GPU 分置，单机档）**
| 能力 | 选型 | 运行位置 | 理由 |
|---|---|---|---|
| 文档解析 | Docling / MinerU | CPU | 文本层+版面+表格+内嵌图一次拿到 |
| OCR | PaddleOCR | GPU（懒加载） | 中文最佳开源 |
| 文本 embedding | bge-m3 | GPU 常驻（~2GB） | 中文效果/成本均衡 |
| Reranker | bge-reranker | GPU（懒加载，~1GB） | 精排收益大、成本低 |
| 视觉 embedding | CLIP / SigLIP（全局单向量） | GPU | Chroma 单向量组合内唯一可行路 |
| VLM caption/图答 | **Qwen-VL-Max / GPT-4o（推荐走 API）**；离线场景可选本地 Qwen2.5-VL-7B 量化 | API / GPU | 本地版占 6~8GB VRAM 且与 embedding 模型互斥加载，仅离线必需时启用 |
| 主 LLM | API（含 fallback_chain） | API | 单机 VRAM 不承载 LLM |
| BM25 分词 | jieba 预分词 → PG tsvector（方案 B，见 §3.4.3）★v4.2 | CPU | 零新增组件 |

## 2.3 模块划分与依赖
| 模块 | 目录 | 职责 | 依赖 |
|---|---|---|---|
| M01 配置 | core/config/ | settings 唯一事实源（env>yaml>default 三级覆盖）、降级开关（5-1）、fallback_chain、**资源档（single_laptop/cluster）**、models.yaml 装配+启动自检（§2.5.4）★v4.2 | — |
| M02 数据库 | core/db/ ★v4.2（原写 core/database/） | engine/models/tenant_ctx/迁移，DDL 单一事实源（§3.3） | M01 |
| M03 RAG核心 | core/rag/ | 已有：consistency/retriever（FTS、hybrid、rerank、RRF）/embedders/chunking/vectorstore/gpu_manager/indexer/loaders(plain_text)/pg_sync_backend；待建：prompt_assembler/query_transform/vision/tables/structured_store/degrade ★v4.4 | M01/M02 |
| M04 模型工厂 | core/models/ | factory + providers，装配与启动自检（§2.5.3）；当前只有 fake provider，真实 provider 待建 ★v4.4 | M01 |
| M05 Agent图 | core/agent/ | state/graph/nodes/prompts，只编排（待建）★v4.4 | M03/M06 |
| M06 MCP | core/mcp/ | client/tool_registry/executor/adapters，只做外部工具（待建）★v4.4 | M01/M07 |
| M07 Trace | core/trace/ | tracer/span/context/exporters/**retention（保留期清理）**（待建）★v4.4 | M01/M02 |
| M08 服务层 | core/services/ | 已有：auth/documents（上传、列表、详情、删除）/kb/recycle/reconcile/passwords；待建：chat/ingestion/session/session_file/image/trace ★v4.4 | M03/M05/M07 |
| M09 API层 | app/api/ | 已有：routes（auth/kb/documents）、deps/errors/security、中间件（logging/tenant）、main/lifespan；待建：users/chat/sessions/trace/admin/system ★v4.4 | M08 |
| M10 工具 | core/utils/ | logger/ids/hash/retry（当前只有 ids）★v4.4 | — |
| M11 前端 | frontend/ | 六视图（目录未建）★v4.4 | M09 |
| M12 部署 | deploy/ | compose 单机+集群、Dockerfile×2、nginx、**备份/恢复/快照脚本**（均为空文件，待填）★v4.4 | 全部 |
| M13 护栏 | app/guardrails/ | BudgetGuard/CircuitBreaker/ContextBudget/SemanticCache（待建）★v4.4 | M01 |
| M14 测试评测 | tests/ | UT + db 测试共 259 个用例；e2e/integration 与 golden_set.jsonl 待建 ★v4.4 | 全部 |

**边界纪律**：`core/rag/` 只放知识检索、`core/mcp/` 只放外部工具、Agent 节点只编排；**任何代码不得感知部署形态**（单机/集群仅差配置，红线 21）。

### 2.3.1 项目目录结构（完整，★v4.4 按现有代码重画）
```
project_root/                          # README.md 目前是空文件
├── backend/
│   ├── app/
│   │   ├── main.py / lifespan.py            # 已建：/health + 三组路由；启动对账与收尾
│   │   ├── cli/create_user.py               # 建用户脚本
│   │   ├── api/
│   │   │   ├── deps.py / errors.py / security.py
│   │   │   ├── middleware/                 # logging / tenant
│   │   │   └── routes/                     # auth / kb / documents；users、chat、sessions、trace 待建
│   │   ├── core/
│   │   │   ├── config/                      # settings / yaml_loader / constants；constants.py 只放非持久化常量，ErrorCode 里留的空占位类是为防循环依赖，带持久化值的枚举在 db/models.py 定义一份 ★v4.3
│   │   │   ├── logging_setup.py
│   │   │   ├── db/                           # engine / base / models / tenant_ctx / migrations(3 个版本)
│   │   │   ├── models/                       # factory + providers/fake；真实 provider 待建
│   │   │   ├── queue/                        # base / local / redis / worker / reconcile_loop
│   │   │   ├── rag/
│   │   │   │   ├── segment.py                # jieba 分词，建索引和查询共用
│   │   │   │   ├── chunking/                 # base / text_chunker
│   │   │   │   ├── embedders/                # service / batch / writes / vector_backend
│   │   │   │   ├── retriever/                # base / fts / hybrid / rerank / fusion
│   │   │   │   ├── vectorstore/              # base / chroma_store / tenant
│   │   │   │   ├── loaders/                  # base / plain_text
│   │   │   │   ├── consistency.py / gpu_manager.py / indexer.py / pg_sync_backend.py
│   │   │   │   ├── preprocessors/ question_transform/
│   │   │   │   ├── structured_store/ tables/ vision/     # 只有 __init__，待建
│   │   │   │   └── prompt_assembler.py degrade.py         # 待建
│   │   │   ├── services/                    # auth / documents / kb / recycle / reconcile / passwords
│   │   │   ├── agent/ mcp/ memory/ trace/    # 只有 __init__，待建
│   │   │   └── utils/                       # ids
│   │   ├── guardrails/                       # 只有 __init__，待建
│   │   └── storage/                          # base / local
│   ├── configs/                              # base / single_laptop / dev / models；prod.yaml 待建
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── unit/                             # 配置/日志/路由/队列/对账/存储/租户上下文等 + rag/
│   │   ├── db/                               # auth / kb / documents(上传、列表详情、删除) / delete / chunk_parent_child / fts / rls 等
│   │   └── e2e/ integration/                 # 空目录；golden_set.jsonl 待建
│   ├── pyproject.toml                        # 没有 requirements.txt
│   ├── Dockerfile / worker.Dockerfile         # 空文件，M12 填
│   └── alembic.ini
├── deploy/                                    # 两个 compose 都是空文件，M12 填
├── docs/                                     # 本文档
├── frontend/ storage/                         # 尚不存在，待建
├── .gitignore .gitattributes README.md
```

## 2.4 数据流（核心链路）
```
上传流：api 校验 → 对象存储原件 → PG 建行 → 提交后 enqueue → 返回 doc_id
        worker 消费 → 解析(loader) → 图片/表格分流 → chunk → 三写入库 → 状态机回写
删除流：api 校验角色与归属 → 处理中拒绝(40901) → 行快照入回收站 ★v4.4
        → 清派生数据（向量/分块/原件，失败记 failures 不阻塞）→ 硬删本行
        删知识库：每篇文档各留一份快照后删除，再删库行 ★v4.4
reconcile：启动时把停在中间状态的文档重新入队；定期清到期回收站快照与孤儿（单机档启动时额外先跑一轮）

问答流：api 鉴权 → Agent 图 session/intent → [semantic] condense → sub_query → 逐条路由
        → 三路并行召回（降级容错） → RRF 融合 → rerank(GPU 信号量串行)
        → 去重+父块扩展 → prompt_assembler → LLM(SSE)
        → [precise] schema linking → 护栏 SQL → 执行 → 结果带单位 → 生成
        → memory_node 落轮次 → archive_node

外部工具流：intent=tool → MCP client（动态 list_tools）→ 熔断判断 → 执行 → 受控异常兜底 → 生成
```

## 2.5 模型底座工厂与配置驱动换底座（★v4.1 新增，开发前置约束）

### 2.5.1 设计原则：改配置即换底座

全系统所有"外部能力"（LLM、VLM、文本 embedding、视觉 embedding、reranker、OCR、解析器、向量库、对象存储、队列）**一律不允许在业务代码里出现具体厂商/实现的名字**。业务代码只依赖抽象接口，实例由工厂在启动时按 `configs/models.yaml` + env 装配。

| 层级 | 抽象接口（Protocol/ABC） | 可换底座（yaml provider 枚举） |
|---|---|---|
| LLM | `LLMClient.chat_stream(messages) -> AsyncIterator[token]` | dashscope(qwen) / openai(gpt) / deepseek / ollama(本地) / fake(仅测试) ★v4.2 |
| VLM | `VLMClient.caption(image, prompt) / answer(image, text, prompt)` | dashscope(qwen-vl-max) / openai(gpt-4o) / local(qwen2.5-vl-7b) / fake(仅测试) |
| 文本 embedding | `TextEmbedder.embed(texts) -> vectors`（含 model_ver 标识） | local(bge-m3) / api(azure-openai / dashscope) / fake(仅测试) |
| 视觉 embedding | `VisualEmbedder.embed(images) -> vectors` | local(clip) / local(siglip) / fake(仅测试) |
| Reranker | `Reranker.rerank(query, docs) -> ranked` | local(bge-reranker) / api(jina) / fake(仅测试)；未配置 = None，检索保持 RRF 序 |
| OCR | `OCREngine.recognize(image) -> text` | paddleocr / none |
| 解析器 | `Loader.parse(data: bytes, filename) -> list[dict]`，返回 block 列表，没有对应解析器抛 `UnsupportedFileError` | docling / mineru / fake(仅测试) ★v4.3 |
| 向量库 | §3.3 已有 `VectorStore` 工厂 | chroma(embedded/server) / milvus(仅集群) |
| 对象存储/队列 | §2.2 已有抽象 | local/minio/s3；local/redis |

`fake` provider 只用于单元测试，生产配置禁止使用。★v4.2

**红线（并入附录 C 第 23 条）**：业务代码 import 不到任何 provider 具体类；`if provider == "openai"` 这类分支只允许出现在 factory 目录内。判定标准：**换模型 = 只改 models.yaml + 重启，业务代码零 diff**。

### 2.5.2 models.yaml（唯一模型事实源，结构示例）
```yaml
# configs/models.yaml —— 所有模型能力集中声明；capability 未配置 = 该能力自动降级（红线 18）
llm:
  primary: { provider: dashscope, model: qwen-max, api_key_env: DASHSCOPE_API_KEY }
  fallback_chain:   # 顺序兜底，对应 5-8
    - { provider: deepseek, model: deepseek-chat, api_key_env: DEEPSEEK_API_KEY }
    - { provider: openai, model: gpt-4o-mini, api_key_env: OPENAI_API_KEY }
vlm:
  provider: dashscope   # qwen-vl-max；离线场景改 local→qwen2.5-vl-7b（§3.4.7 互斥规则生效）
text_embedding: { provider: local, model: bge-m3, model_ver: bge-m3-v1, device: gpu }   # model_ver 内嵌 collection 名（红线 10）
visual_embedding: { provider: local, model: siglip, model_ver: siglip-v1, device: gpu }
reranker: { provider: local, model: bge-reranker-v2-m3, device: gpu, lazy_load: true }   # 整段缺省 = 不做 rerank
ocr: { provider: paddleocr, device: gpu, lazy_load: true }
parser: { provider: docling }
vectorstore: { provider: chroma, mode: embedded }   # 集群档: server 或 milvus
```
说明：`device: gpu` 不可达时由 gpu_manager 自动落 CPU；`api_key_env` 对应的环境变量为空时，该能力按缺失处理，不阻止启动。

### 2.5.3 工厂装配与一致性约束
1. **统一入口**：`core/models/factory.py` 提供 `get_llm()/get_vlm()/get_text_embedder()/get_reranker()` 等入口；lifespan 启动时按 models.yaml 装配并做启动自检：缺配置或缺 `api_key_env` → 该入口返回 `None` 并记录原因，`capability_report()` 可查，**不启动失败**；`reset_for_test()` 供测试重置。★v4.2
2. **本地模型统一走 gpu_manager**（§3.4.7）：凡 provider 为 local 且 device:gpu 的能力，获取实例必须经 GPU 信号量+懒加载通道，factory 不绕过；
3. **embedding 一致性**：`model_ver` 同时写进 collection 名与 chunk metadata，检索侧校验一致，不一致即拒检并提示重建——换底座不会静默产出错误向量；
4. **降级语义统一**：某 capability 缺失/运行时故障，走 §3.4.5 两层降级矩阵，工厂只负责"报缺失"，不负责兜底逻辑；
5. **目录落位**：`core/models/`（factory.py + providers/{dashscope_llm, openai_vlm, local_embedder, fake_*, ...}，一 provider 一文件）；`core/rag/gpu_manager.py` 保持不变；业务模块（如 `rag/embedders/service.py`）只消费工厂接口；
6. **测试（M14 增补）**：架构守卫 UT 断言业务目录（`core/services`、`core/rag`、`app/api`，新模块建立时同步扩大范围）的源码中不出现 `models.providers` 的引用；集成测试用 FakeLLM/FakeEmbedder 两条 provider 跑同一 golden_set，结果结构一致。★v4.2

### 2.5.4 对既有内容的联动修订
| 位置 | 修订 |
|---|---|
| M01 职责 | 增加「models.yaml 装配+启动自检」（与 settings 同为唯一事实源） |
| M03 职责 | embedders/vision 等目录收编为对 factory 接口的消费方，实现下沉到 core/models/providers |
| §2.2 选型表 | 表述改为"默认选型（见 models.yaml），均为可换 provider" |
| 附录 C | 增补第 23 条红线（见 2.5.1） |

---

# 3. 详细设计（How - 微观）

## 3.1 核心流程时序

**文档入库（含三写一致性）**
```
api → storage.put原件 → PG(documents: uploading) → 提交事务 → enqueue → 200{doc_id}
worker: 状态→parsing → loader 解析 → 图片线/表格线分流 → chunker → 状态→indexing
        → 对象存储(原图) → PG 事务(image_records / tables / chunks，tsv 为生成列随 chunk 同事务落库)
        → Chroma(upsert×2) → 成功: indexed | 部分失败: partial(failed_items 入重放队列) | 整体失败: failed
reconcile: 每日扫三类孤儿 → dry-run 报告 → 幂等清理
```
★v4.2：没有独立的全文索引写入，`chunks.tsv` 由 PG 从 `content_seg` 派生。
★v4.4：先提交再入队。同进程 LocalQueue 下，worker 可能在事务提交前取到任务、查不到文档，状态永远停在 `uploading`。

**语义问答**
```
前端 → api(JWT) → Agent图: session→intent(规则+LLM双层) → retrieve:
  condense(有历史才调) → sub_query(≤4) → 每条 classify_route
  → gather(向量+视觉+BM25, return_exceptions) → RRF(k=60)
  → rerank(过 GPU 信号量；未配/失败/超时用 RRF 序)
  → 子块扩展父块 → prompt_assembler(文本+原图+表格, 来源标记) → LLM 流式生成(SSE)
  → memory_node(turn 幂等落库) → END
任一环节故障 → 对应降级路径 → trace 记 degraded=true → SSE degraded 事件 → 前端降级提示条
```

## 3.2 接口设计
统一约定：JWT Bearer 认证；响应包 `{code, message, data}`；分页 `page/page_size`；所有资源按 tenant 隔离；限流按 **tenant+user 双维度**（中间件，Redis 滑窗）。请求入口的 `deps.py` 负责每请求一个 session、`set_tenant`，以及校验入参 `kb_id` 属于当前租户（§3.3）。★v4.2

**核心 API**（状态列为实现现状 ★v4.4；未标「已实现」的均为待建）
| 路径 | 方法 | 入参 | 出参 | 状态 |
|---|---|---|---|---|
| /api/v1/auth/login | POST | username, password | access_token, refresh_token, user, role | 已实现 |
| /api/v1/auth/refresh | POST | refresh_token | access_token | 已实现 |
| /api/v1/users | GET/POST/PATCH | — | 用户管理（RBAC） | 待建 |
| /api/v1/kb | GET | page, page_size | 知识库列表，任何已登录角色；分页返回 items / total / page / page_size ★v4.3 | 已实现 |
| /api/v1/kb | POST | name, description | 建库，仅 admin；建库时固化当前向量模型版本；向量模型未配置 50301；同租户重名 40001 ★v4.3 | 已实现 |
| /api/v1/kb/{kb_id} | GET | — | 知识库详情，任何已登录角色；别的租户的库 40401 ★v4.3 | 已实现 |
| /api/v1/kb/{kb_id} | DELETE | — | 仅 admin。库里每篇文档各留一份快照后删除，再删库行；有文档在处理中返回 40901（data 带doc_ids），一篇不动；别的租户的库 40401 ★v4.4 | 已实现 |
| /api/v1/documents | GET | kb_id?, status?, page, page_size(≤100) | 文档列表，任何已登录角色（含 readonly）；返回 items / total / page / page_size；item 含 doc_id、kb_id、filename、status、size_bytes、content_hash、failed_count、created_at、updated_at；按 created_at 倒序、id 为次序键；kb_id 归属先在 RLS 会话校验，别的租户的库 40401 ★v4.4 | 已实现 |
| /api/v1/documents | POST | multipart：file、kb_id、force | doc_id（异步返回）。检查顺序：角色→库归属→解析器→向量模型版本→类型→大小。admin 和 member 可传，其他角色 40301；别的租户的库 40401；类型不在白名单、超过大小上限或空文件 40002；库固化的向量模型版本与当前不一致 40001；解析器或向量模型未配置 50301；同一库内同内容且未 force 40901；force=true 时重建已有文档并返回其 doc_id（`rebuilt=true`）；队列满 42901，本次上传整单撤销 ★v4.3 | 已实现 |
| /api/v1/documents/{id} | GET | — | 文档详情，任何已登录角色：列表项全部字段 + mime_type、error_msg（非空列，没出过错是空串 `""`）、failed_items；别的租户或不存在 40401；page_count 未建 ★v4.4 | 已实现 |
| /api/v1/documents/{id} | DELETE | — | 级联删除结果（已清步骤与 failures，见 §3.5）；仅 admin 和 member；处理中 40901（data 带 status）；不存在 40401 ★v4.4 | 已实现 |
| /api/v1/documents/{id}/reindex | POST | scope(doc/image/table/chunk), ids? | **子项级重放**任务 id ★v4.1 明确 | 待建 |
| /api/v1/chat | POST | session_id?, query, kb_id?, attachments?, stream=true | **SSE 事件流（见下表）** | 待建 |
| /api/v1/sessions | GET/POST | —/kb_id, title? | 会话列表（含 context_policy） | 待建 |
| /api/v1/sessions/{id} | DELETE/PATCH | —/status(archive) | 级联清理/归档 | 待建 |
| /api/v1/sessions/{id}/turns/{turn_id} | DELETE | — | 撤销整轮 | 待建 |
| /api/v1/session-files | POST | session_id, file, mode(temp/ingest) | file_id | 待建 |
| /api/v1/images/{id}/raw | GET | — | 302 签名 URL（鉴权回链） | 待建 |
| /api/v1/trace/{run_id} | GET | — | span 树（kind/degraded/token） | 待建 |
| /api/v1/debug/retrieval | POST | query, kb_id | **各路召回原始得分+RRF/rerank 序对照**（调优用）★v4.1 补 | 待建 |
| /api/v1/admin/reconcile | POST | dry_run? | 孤儿扫描报告 | 待建（暂缓，需要时再做） |
| /api/v1/system/degrade | GET | — | 能力开关状态+降级率+GPU/模型加载状态 | 待建 |

**SSE 事件协议（前后端联调契约，★v4.1 新增）**
| event | data 结构 | 说明 |
|---|---|---|
| token | `{text}` | 生成增量 |
| citation | `{type: text/image/table, doc_id, page, image_id?, table_name?, bbox?}` | 引用来源（图片回链用 image_id） |
| table_result | `{table_name, columns[], rows[], sql_masked, row_count}` | Text2SQL 精确路结果 |
| sub_query | `{queries[]}` | 拆解出的子查询（前端可折叠展示） |
| degraded | `{reason, fallback}` | 降级提示（前端标黄条） |
| turn_end | `{turn_id, token_in, token_out}` | 轮结束（前端启用撤销按钮） |
| error | `{code, message}` | 失败（对齐错误码表） |

**错误码定义（前端联调依据）**
| code | HTTP | 含义 | 前端处理 |
|---|---|---|---|
| 0 | 200 | 成功 | — |
| 40001 | 400 | 参数校验失败 | 表单标红 |
| 40002 | 400 | 文件类型/大小不支持 | toast |
| 40101 | 401 | 未认证/token 过期 | 刷新或跳登录 |
| 40301 | 403 | 角色不足（RBAC）。跨租户访问不走这个码，资源按不存在返回 40401 ★v4.3 | 提示无权限 |
| 40401 | 404 | 资源不存在 | 404 页 |
| 40901 | 409 | 两种含义：① 同一知识库内 content_hash 重复且未 force（data 带doc_id、kb_id）；② 文档或知识库正在处理中、不能删除（data 带status 或 doc_ids）★v4.4 | ① 提示可 force 重跑；② 提示稍后再删 |
| 42201 | 422 | BudgetGuard 预算超限(reject) | 提示额度 |
| 42901 | 429 | 限流（tenant+user 双维度）；或入库队列已满，此时本次上传已整单撤销 ★v4.3 | 退避重试提示 |
| 50001 | 500 | 检索三路全失败（熔断） | 友好提示+降级条 |
| 50002 | 500 | 生成全链失败（含 fallback） | 返回原文片段兜底 |
| 50003 | 500 | GPU OOM（本地模型） | 自动降级 CPU/退 API+提示 |
| 50301 | 503 | 依赖不可用且无降级路径；含解析器或向量模型未配置、队列正在关闭 | 稍后重试 |
| 50000 | 500 | 未归类的内部错误；细节只写日志，不返回给前端 ★v4.3 | 友好提示 |

## 3.3 数据模型（唯一 schema 事实源）
所有租户业务表含 tenant_id（库端约束 `tenant_id <> ''`）；PG 开 RLS（FORCE ROW LEVEL SECURITY + tenant 会话变量，业务连接用非 owner 角色，8-1）。写入的 tenant_id 只由 `core/db/tenant_ctx.py` 在 session flush 时统一加盖，业务代码不得手填；没有租户上下文时不得回退为无租户会话。★v4.2

**检索与多模态实体** ★v4.2 重写
```sql
documents(id, tenant_id, kb_id, filename, mime, content_hash,
          status(uploading/parsing/indexing/indexed/partial/failed)，没有 deleted ★v4.3,
          failed_items JSONB, -- [{type:image|table|chunk, id, reason, retry_count}]
          page_count(未建), created_at, updated_at；没有 deleted_at，删除不软删 ★v4.3)
image_records(id, tenant_id, doc_id, page, bbox JSONB, image_type, object_key,
              caption, caption_status(ok/failed), ocr_text, ocr_status, phash,
              text_offset INT, text_length INT, created_at)
-- 精确数据路由：登记业务库里的表，供 NL2SQL 用 ★v4.4 按代码修正
schema_registry(id INT, tenant_id, table_name, dsn_alias,   -- 指向 settings.database.business_dsns 的一个库
                owner_dept,            -- 部门级权限校验用
                columns JSONB,         -- [{name, type, comment}]
                row_count_approx BIGINT, enabled BOOL)
                -- UNIQUE(tenant_id, table_name, dsn_alias)
-- 文档内抽取表格的登记（带 doc_id、table_desc）和 table_rows 尚未建，表格线实现时再定 ★v4.4
table_rows(id, schema_id, row_index INT, row_data JSONB)

-- 回收站（唯一删除通道）★v4.4：删除一律走服务层，先把原行快照写进本表，再删原行；原表没有"软删状态"
recycle(id BIGINT, tenant_id, source_table,    -- documents / knowledge_bases / ...
        source_pk varchar(64),                 -- 原表主键，按字符串存
        row_snapshot JSONB, deleted_by uuid, deleted_at)
-- 没有到期时间列：保留期从 deleted_at 起算，到期快照由 reconcile 清除

-- chunk（表名 chunks）—— 全文索引内嵌，没有独立的 fts 表
chunks(
  id          uuid PK,            -- 同时是 chroma 里的 id，与 FTS 路返回的 id 同值，RRF 跨路去重
  tenant_id   varchar(64),        -- RLS 键
  doc_id      uuid FK → documents.id ON DELETE CASCADE,
  chunk_type  enum(text / table / image_ref),
  seq         int,                 -- 文档内顺序，UNIQUE(doc_id, seq)
  content     text,               -- 文本内容 / 表格 markdown 化
  token_count  int,
  page_no     int null,
  bbox        jsonb null,         -- 表格/图片定位框
  metadata    jsonb,              -- header_path 等
  vector_id   varchar(128),       -- 向量写入后的回填
  content_seg text,               -- jieba 预分词结果，ORM 监听器从 content 派生，content 不变不重算
  tsv         tsvector GENERATED ALWAYS AS
              (to_tsvector('simple', coalesce(content_seg, ''))) STORED   -- persisted，GIN(tsv)
)
索引：chunks(tenant_id, chunk_type)；GIN(chunks.tsv)。
```
全文检索固定用方案 B：入库前 jieba 预分词写入 `content_seg`，`tsv` 用 `'simple'` 配置只做切空格；查询词走**同一个** `segment()`，加引号转义后拼 `to_tsquery`。`content_seg` 和 `tsv` 都不单独写入，不存在与 chunk 不同步的问题。★v4.2

**会话实体（turn 为基本单位）**
```sql
sessions(id, tenant_id, user_id FK→users ON DELETE SET NULL, title, created_at)
turns(id, tenant_id, session_id FK→sessions ON DELETE CASCADE,
      agent_task_id FK→agent_tasks ON DELETE SET NULL, seq, question, answer,
      route enum(rag/structured/agent/chitchat), degraded JSONB,
      citations JSONB, created_at, UNIQUE(session_id, seq))
tool_calls(id, tenant_id, turn_id FK→turns ON DELETE CASCADE, seq, tool_name,
           args JSONB, result JSONB, status(running/ok/failed/skipped),
           error_msg, started_at, finished_at)
agent_tasks(id, tenant_id, session_id FK→sessions ON DELETE CASCADE, goal, plan JSONB,
           status(planning/running/waiting_user/done/failed/cancelled),
           step_cursor, context JSONB, result JSONB, error_msg, created_at, updated_at)
traces(id uuid, tenant_id, turn_id FK→turns ON DELETE SET NULL,   -- 删 turn 保留 trace
       trace_id varchar(64),        -- 贯穿一次请求
       span_name varchar(128),      -- rewrite / retrieve / rerank ...
       span_data JSONB, created_at)  -- 耗时/入参摘要/命中数
   -- kind/status/token/degraded 和 parent_span_id 没有独立列 ★v4.4
audit_logs(id BIGINT, tenant_id, user_id FK→users ON DELETE SET NULL,   -- 删用户置空
           action,            -- login/upload/delete/query ...
           target, detail JSONB, created_at)
```

**向量库租户策略（★v4.2 按代码修订，解决 collection 爆炸）**
- **共享 collection**：全租户共用，名字只含模型版本：`rag_text_{model_ver}` / `rag_visual_{model_ver}`（`vectorstore/tenant.py` 的 `collection_name(model_ver, kind)`）；
- **metadata 不含 tenant_id**，只含 `kb_id`、`doc_id`、`chunk_type` 等；**所有检索必带 `kb_id` 过滤**（`kb_filter`），空过滤直接拒绝；
- **租户边界在 PG 一侧**：知识库归属租户，`knowledge_bases` 表受 RLS 保护。**传入检索的 `kb_ids` 必须先在 RLS 会话中校验归属**，由 API 依赖层（`deps.py`）落实，检索组件不做跨租户兜底；
- **单租户升格为独立 collection `rag_text_{model_ver}_tenant_{id}`：后置**，当前未实现，触发条件为单租户向量量超阈值（默认 500 万条）或合规要求物理隔离；
- 策略由 `vectorstore/tenant.py` 统一收口，检索/写入/级联删全部经由它路由，切换租户策略不改业务代码。

关键索引与关系：turns:messages=1:N；`turns(session_id, turn_index)` 有序支撑取最近 N 轮；`GIN(chunks.tsv)` 承载 BM25；`session_messages(turn_index)` 冗余免 JOIN。

## 3.4 关键算法 / 策略

### 3.4.1 多模态摄入
**图片线（2-1/2-2/2-3）**——一张图四种表示，原则「Chroma 找图、PG 管图、对象存储存图」：

| 表示 | 用途 | 存储 |
|---|---|---|
| 原图二进制 | 回链展示、喂多模态 LLM | 对象存储 `{doc_id}/{image_id}.png` |
| VLM caption | 语义检索+进上下文 | Chroma(text)+PG |
| 全局视觉单向量 | 以图搜图、跨模态召回 | Chroma(visual) |
| OCR 文本 | 图内精确文字/数字 | PG |

管道：`image_filter`（pHash 去重+尺寸阈值 64×64+去装饰）→ `classifier`（chart/table 图→表格线；其余→caption 线）→ caption+视觉向量+OCR → 三处落库。**caption 失败按失败处理（4-6）**：重试 3 次标 failed 不写脏 caption，原图/向量/OCR 照常入库仍可召回，failed_items 记 `{type:image, id}` 可子项级重放。

**表格线（2-4）**——结构化+语义双写：TSR→PG 建表+schema_registry（Text2SQL）；行组带表头+单位→Chroma；Markdown 兜底；大表靠 SQL 聚合不塞全表。抽取表格自己的登记表未建，现有 schema_registry 登记的是业务库表 ★v4.4

### 3.4.2 chunk 策略（3-1/3-2/2-5/3-3）
1. **结构化感知切分**：按标题层级/段落/版面切，不切断标题/表格/占位符；带 heading_path/page/section_id；无结构退化 512/64；
2. **parent-child**：子块 256 检索 / 父块 1024 生成；
3. **占位符按位回插**：按 text_offset/text_length 回插；
4. **模型版本锁定**：collection 名内嵌模型标识，换 embedding=新 collection 全量重建。

### 3.4.3 检索链路（1-5~1-8）
- **condense（1-6）**：最近 N 轮+当前 query→standalone_query；无历史直通；失败回退原 query。
- **sub_query（1-7）**：拆原子子查询≤4，各自路由；失败不拆解。
- **classify_route（1-5）双层**：规则快判（聚合/比较/排序/数值单位→precise；开放疑问/问图词→semantic；双强→hybrid）+ 轻量 LLM（confidence<0.6 保守 hybrid）；LLM 挂回退规则，再兜底 semantic。
- **三路并行召回（1-2/1-3）**：文本向量+视觉向量+BM25 并行 `gather(return_exceptions=True)`，任一路挂跳过；RRF `score(d)=Σ 1/(60+rank_i(d))`。
- **BM25（PG 全文检索，只读）★v4.2**：查 `chunks.tsv`，`documents.kb_id` 永远参与过滤，RLS 由 session 生效；查询词与索引用同一个 `segment()`，词间 OR，`ts_rank_cd` 排序；`to_tsquery` 的词元全部来自分词器并加引号转义，用户输入不会变成查询语法；返回的 `SearchHit.id = chunks.id`，与向量路同值，RRF 才能跨路去重；异常原样抛出，由 `HybridRetriever` 记为 `fts_failed`。
- **Cross-Encoder 重排（1-4）★v4.2**：开关 `retrieval.enable_rerank`，默认开，请求级参数可覆盖；过 GPU 信号量（单机串行）；未配 reranker、失败或超时都保持 RRF 序，并记入降级（显式关掉时不记）。
- **Text2SQL（1-8）三道护栏**：只读单条 SELECT；白名单∈schema_registry 按 tenant 隔离；强制 LIMIT+statement_timeout。schema linking 先行，结果列带单位；执行失败跳过精确路。

### 3.4.4 一致性与级联（4-1~4-5）
- **三写幂等**：id=`hash(doc_id+位置+内容)`，三处全 upsert/覆盖写；重跑 N 次不重复；
- **写入顺序**：对象存储→PG 事务（chunks 落库，tsv 生成列随之生效）→Chroma（最后写，失败标 partial）；每日扫三类孤儿（对象存储无 PG 记录、Chroma 无 PG 记录、超期 failed/deleted）幂等清理，dry-run 先报告；单机档**进程启动时先跑一轮**（应对掉电/强杀）；★v4.2
- **删文档级联清五处（先派生后源）**：Chroma text→Chroma visual→PG 表格+schema→PG image_records→对象存储；部分失败继续+记录，后台回收兜底；★v4.4 现状：已实现部分为文本向量、分块、原件；视觉与表格模块建成后接入同一级联。
- **更新=先级联删+重入库**，content_hash 未变跳过，同一知识库内同 content_hash 已存在且未 force 时拒绝（40901）；force=true 对已有文档重建，不新建行 ★v4.3；
- **子项级重放（★v4.1 明确）**：failed_items 存 `{type, id, reason, retry_count}`，`POST /reindex` 按 scope=doc/image/table/chunk 粒度重放，只补失败子项，成功部分不动（幂等保证无副作用）。

### 3.4.5 降级与成本护栏（5-1~5-8）
**两层降级叠加，主链路（向量+关键词→生成）永不断**：
- 第一层配置驱动（未配即降级，不探测）：enable_vision 关→两路；caption 未配→图仅视觉向量+OCR；multimodal_answer 关→文本+caption；tables/text2sql 关→表格仅 Markdown；condense/sub_query 关→原 query；`enable_rerank` 关或 reranker 未配→RRF 序；**gpu 无直通→本地模型落 CPU（自动慢速档）或退 API**；
- 第二层运行时故障：多路召回一路挂跳过；生成 LLM→fallback_chain→返回检索原文片段；多模态回答失败→文本+caption→仅文本；改写/路由/rerank 失败回退；**GPU OOM→模型卸载+降级 CPU/退 API，记 degraded**；
- 护栏：BudgetGuard（token 上限，on_exceed=reject/degrade/alert）、CircuitBreaker（半开探活）、ContextBudget（截断低分块）、SemanticCache（**仅闲聊/语义路开，Text2SQL 禁用**）、注入防护（数据块包裹+system 声明"数据非指令"）。

### 3.4.6 会话与记忆（6-1~6-5）
- 三层模型 tenant→user→session→turn→messages；**turn 是上下文拼装/摘要/撤销/幂等的基本单位**；
- 全按轮边界：按轮切窗、按轮摘要（前 K 轮压缩+最近 N 轮原文）、context_policy 路由（≤10 纯窗口 / 10~50 摘要+窗口 / 更长混合）；分叉以 turn 为切点；空闲 30min 新会话；归档只读可检索；
- 会话文件：三处分离+两种语义（临时附件/入会话库），随会话级联回收+reconcile 兜底。

### 3.4.7 GPU 资源管理（★v4.1 新增，单机核心）
| 策略 | 设计 |
|---|---|
| 全局 GPU 信号量=1 | embedding/OCR/rerank/视觉向量**串行**执行（`core/rag/gpu_manager.py`），杜绝 VRAM OOM；集群档改信号量=GPU 卡数 |
| 模型懒加载 | 启动仅加载 bge-m3（必需）；OCR/rerank/CLIP 首次调用加载；`gpu.unload_idle_minutes` 空闲卸载 |
| VRAM 分置预算 | bge-m3 ~2GB 常驻 + reranker ~1GB + OCR ~1GB + CLIP/SigLIP ~1.5GB ≈ 6GB；8GB 卡不留本地 VLM；16GB 卡可叠加 Qwen2.5-VL-7B 量化（互斥：启用本地 VLM 时其余模型强制走 CPU） |
| OOM 自愈 | 捕获 CUDA OOM→卸载低优先级模型→降级 CPU/退 API→记 degraded |
| 可观测 | system API 暴露 VRAM 占用/已加载模型/信号量队列深度 |

### 3.4.8 Agent 图与 MCP（9-1/9-2）
```
START → session_node → intent_node → [条件路由]
   ├─ knowledge → retrieve_node(condense前置→retriever) → generate_node → memory_node → archive_node → END
   ├─ tool → tool_node → generate_node → memory_node → archive_node → END
   ├─ clarify → clarify_node → END
   └─ chat → generate_node → memory_node → archive_node → END
```
AgentState：`retrieval_context / route / sub_queries / degraded_flags`。MCP：stdio/sse-streamable-http 双传输；空闲超时重连，断连标 tool_registry 失效；超时/异常→受控异常记 trace；熔断打开跳过工具直接降级。

## 3.5 状态机

**文档入库状态机（4-2）**
```
uploading → parsing → indexing → indexed
   │          │            └──────┴─→ partial（主体可检索，failed_items 支持子项级重放→indexed）
   └──────────→ failed（retry 整篇重放，先级联删残留）

删除（★v4.4 已实现）：不软删，`documents.status` 里没有 deleted 状态。
  api（admin/member）→ 处理中（uploading/parsing/indexing）拒绝，40901 带 status
  → 改为“整行快照入 recycle（保留 7 天）→ 清派生数据：向量、分块、原件
  （先派生后源；某一步失败继续往下清，记入返回值的 failures，不阻塞）
  → 硬删本行（chunks 靠外键级联随行删除）
  回收站到期快照由 reconcile 定期清除；prune.sh 为集群档的补充手段。
```

**Agent 轮次状态机（turn.status）**：running → completed | failed | cancelled；重试同轮以 `UNIQUE(session_id, turn_index)` 幂等覆盖；撤销 `DELETE WHERE turn_id=?` 清整轮。

**子状态**：caption_status/ocr_status/table_status(ok|failed|degraded)——子项失败不影响主体可检索性，均可重放。

**熔断器**：closed →（连续失败达阈值）open →（reset_timeout）half-open → 探活成功 closed / 失败回 open。

**GPU 模型状态**：unloaded → loading → loaded →（OOM/空闲超时）unloaded。

---

# 附录

## A. 非功能、部署与运维要点

**性能（7-2）**：集群档 Gunicorn 多 worker+多副本；**单机档 Uvicorn 1~2 worker+worker×1**；连接池按容量配置；入库/caption/embedding/reconcile 走队列削峰（单机可用 LocalQueue）；语义缓存/路由结果/权限令牌走 Redis；昂贵路信号量隔离（**单机 GPU 信号量=1 串行**）；LLM 全 SSE 流式。

**可恢复性（单机档，替代 HA 承诺）**：数据不丢——PG/Chroma persist/storage 三处持久化卷+每日快照（backup.sh）；快速恢复——`docker compose up -d`（restart: unless-stopped）+ 启动 reconcile + partial 自动重放，RTO≤10min；容器 healthcheck+mem_limit 防 vmmem 吃光内存。**集群档（7-3）**：多副本+LB+降级链+主从+熔断退避。

**备份一致性顺序（★v4.1 新增）**：backup.sh 按序「① 暂停 enqueue（/admin/maintenance on）→ ② PG pg_dump → ③ Chroma persist 目录快照 → ④ 对象存储增量 → ⑤ 恢复 enqueue」；恢复按逆序+启动 reconcile 校验三处一致。

**安全（8-1/8-2）**：租户隔离五面，PG RLS fail closed；JWT（含 refresh）+RBAC+bcrypt；**`JWT_SECRET` 只来自环境变量，为空或等于占位值 `change-me` 时一律拒绝启动，不分档（`dev.yaml` 也是共享集群）**★v4.2；参数化查询；回链 302 签名 URL；审计日志；限流 tenant+user 双维度。

**可观测（8-3/8-4）**：run_id/session_id/parent_span_id 贯穿，span 记 name/kind/status/token/degraded；kind 含 vision/table/text2sql/query_transform/degrade（SQL 脱敏）；**trace 保留期默认 30 天**（trace/retention + prune.sh 定期清理归档）；降级率看板+回答内降级条；单机档加 GPU 状态看板。

**环境变量与配置优先级（★v4.1 新增）**：`env > configs/{profile}.yaml > base.yaml > 代码默认`。关键 env：`CONFIG_PROFILE`（single_laptop/dev/prod）、`DATABASE_URL`、`REDIS_URL`、`STORAGE_BACKEND`（local/minio/s3）、`CHROMA_MODE`（embedded/server）、`QUEUE_BACKEND`（local/redis）、`OPENAI_API_KEY/DASHSCOPE_API_KEY/DEEPSEEK_API_KEY`（或对应 LLM/VLM key）、`JWT_SECRET`、`HF_HOME`（模型缓存卷）。配置中心（Nacos/Apollo）仅在集群档可选接入。★v4.2 补两条：
- **settings 不读取 `.env` 文件**。`env` 指进程环境变量；本机直接跑 `pytest` 或 `uvicorn` 时要先在 shell 里导出，`.env` 里的值不会自动生效；
- **容器环境的 `.env` 由 compose 的 `env_file` 注入**（`docker-compose.single.yml`，M12 接线）。`settings` 对 `JWT_SECRET` 的校验在 `get_settings()` 首次调用时执行，有缓存，每个进程只跑一次；`tests/conftest.py` 给测试进程一个固定的测试密钥，测试不依赖本机 shell。

**Windows/WSL2 单机注意事项（★v4.1 新增）**：
1. 数据卷必须放 WSL2 ext4（Docker named volume 或 `\\wsl$\...`），**严禁挂 `/mnt/c/...`**（9P I/O 慢 10 倍以上，Chroma/PG 明显卡）；
2. `HF_HOME` 设独立 volume，避免重建容器重新下载模型；
3. compose.single.yml 显式 `gpus: all`（CUDA on WSL）+ `deploy.resources.limits.memory`；无 GPU 环境自动降级 CPU 慢速档；
4. Windows 电源：服务场景禁「合盖睡眠」；休眠冻结容器由启动 reconcile + 快照兜底；
5. NVMe 预留 ≥ 100GB（模型缓存 ~10GB + 向量库 + PG + storage）。

**容量规划**：单机档基线 5~20 QPS、5 并发入库、10 万 chunk 量级（Chroma 内存占用可控）；集群档按 200 QPS/50 并发设计，向量按「文档数 × chunk 数 × 2 collection（共享策略后为 2 个全局 collection）」预估，PG 表格行与 trace 按 tenant 分区可演进。

**部署与分阶段点亮（10-2）**：`deploy/docker-compose.single.yml` 单机一键全栈（主形态）→ `docker-compose.yml`/k8s 集群（演进）。阶段 1 文本向量+表格双写 → 阶段 2 caption+BM25+rerank+condense+路由 → 阶段 3 视觉向量+多模态回答+Text2SQL+三写一致性+级联删+降级 → 阶段 4 全量评测+reconcile+看板 → 预留 5 集群化+换 Milvus 承载多向量。单机档建议点亮顺序：先纯 CPU/API 路径跑通，再开 GPU 本地模型（embedding→OCR→rerank），最后视 VRAM 余量决定本地 VLM。

**测试评测（10-1）**：UT（chunker/RRF/SQLGuard/image_filter/condense/路由/确定性 id/**gpu_manager 状态机**/租户上下文/**架构守卫：业务目录无 provider import**★v4.2）；集成（testcontainers：三写幂等重跑、级联删五处清空、caption 失败→partial+子项重放、Text2SQL 端到端、多路降级、孤儿回收、**GPU OOM 自愈模拟**、RLS 跨租户拦截）；E2E（httpx：上传→入库→问答含图片回链/表格精确/降级）。**golden_set.jsonl 判分**：route 准确率、Recall@K、精确路行级一致、LLM-as-judge 覆盖度；护栏负例 100% 拦截/降级/标 partial，**未达阈值不放行**。另增单机基准脚本：实测 QPS/P95/VRAM 峰值写入 README。

## B. 特性 → 章节 → 模块反查索引

| 特性组 | 依据章节 | 落位模块 |
|---|---|---|
| 1-1~1-9 检索生成 | §3.4.3/§3.4.8/§3.2 | M03 retriever/reranker/query_transform/prompt_assembler |
| 2-1~2-5 多模态入库 | §3.4.1/§3.4.2 | M03 vision/tables/chunking + M02 + storage |
| 3-1~3-4 chunk向量 | §3.4.2/§3.3 | M03 chunking/vectorstore+tenant.py + M01/M02 ★v4.2 |
| 4-1~4-6 一致性 | §3.4.4/§3.5 | M02 upsert + M03 consistency + M08 |
| 5-1~5-8 降级护栏 | §3.4.5 | M01 + M03 fallback_chain + M13 |
| 6-1~6-5 会话记忆 | §3.4.6/§3.3 | M02 session/turn repo + memory/ + M08 session_file |
| 7-1~7-5 架构部署 | §2.1/附录A | M09/M12/M02/queue/ |
| 8-1~8-4 安全观测 | 附录A/§3.2 | M01/M02 RLS/M07(retention)/M09/M11 |
| 9-1~9-2 Agent工具 | §3.4.8 | M05 agent + memory/ + M06 mcp |
| 10-1~10-2 评测落地 | 附录A/§1.3 | M14 + M01/M12 |
| ★GPU 资源管理（v4.1） | §3.4.7 | M03 gpu_manager + configs/models.yaml |
| ★模型工厂（v4.1） | §2.5 | M01 models.yaml + core/models/factory.py ★v4.2 |
| ★删除与回收站（v4.4） | §3.5/§3.4.4/§3.3 | M08 services/recycle、documents、kb + queue/reconcile_loop ★v4.4 |

## C. 关键设计决策与红线（24 条）
1. ColQwen/ColPali 多向量已砍；视觉召回用「全局单向量+caption+rerank」兜，未来换 Milvus。
2. Text2SQL 必过三道护栏（只读/白名单按 tenant 隔离/强制 LIMIT+超时），schema linking 先行、结果带单位。
3. 图片三处分离（对象存储/PG/Chroma），禁止原图塞 PG 或 Chroma，依赖 ObjectStorage 抽象。
4. 占位符必须按 text_offset 按位回插。
5. 图片必须过滤（pHash+尺寸+去装饰）防向量库污染。
6. 表格双写+行组带表头单位；大表靠 SQL 聚合不塞全表。
7. 评测先行：golden_set 决定开关与阈值，护栏负例 100% 拦截。
8. 多租户贯穿五面，PG RLS 兜底 fail closed。
9. Agent 与 RAG/MCP 边界：core/rag 只检索、core/mcp 只工具，Agent 节点只编排。
10. chunk 结构化感知+parent-child；换 embedding=新 collection 全量重建。
11. 三写一致性：确定性 id+upsert 幂等+状态机+孤儿回收；顺序对象存储→PG→Chroma；全文索引由 `chunks.tsv` 生成列派生，应用层不单独写全文索引。★v4.2
12. 删除/更新级联：删文档清五处；更新=先删后重入库；content_hash 命中跳过。
13. VLM caption 失败按失败处理：标记+隔离+可重放，不悄悄塞空描述。
14. 优雅降级：gather(return_exceptions) 一路挂不整体报错，仅三路全失败才硬报错。
15. condense+sub_query（≤4）失败均回退原 query；路由规则+LLM 双层逐级兜底。
16. 架构三红线：无状态/异步优先/全链路幂等。
17. 检索基本盘=向量+关键词常驻，其余按开关叠加。
18. 降级配置驱动：settings 唯一事实源，未配即降级，运行时不探测。
19. 会话轮次为上下文基本单位：按轮切窗/摘要/撤销/幂等，杜绝按条数拦腰截断。
20. 会话文件三处分离+两种语义，随会话级联，reconcile 兜底。
21. **★部署形态只活在配置里：单机档（single_laptop.yaml）与集群档零代码差异；任何代码不得 if 单机 else 集群，差异一律通过配置档/工厂/抽象接口表达。**
22. **★单机 GPU 信号量=1 串行 + 模型懒加载，OOM 自动降级；本地 VLM 与常驻 embedding 模型互斥加载。**
23. **★业务代码 import 不到任何 provider 具体类；`if provider == "..."` 这类分支只允许出现在 factory 目录内。换模型 = 只改 models.yaml + 重启，业务代码零 diff。（§2.5.1）**
24. **★向量检索不带 tenant_id 过滤，租户边界靠 kb_id：传入检索的 kb_ids 必须先在 RLS 会话中校验归属；没有租户上下文不得开无租户会话读库。（§3.3）★v4.2**
    例外只有两处，都是系统级的只读访问，不接收外部输入，不用于业务请求：① 启动对账用不受行级安全策略约束的连接做一次固定 SELECT，找出停在中间状态的文档重新入队；② 登录时按用户名查找用户，用户名是全局唯一的，此时还不知道租户。★v4.3**
25. **★删除只有回收站一个通道：先快照入 recycle 再硬删原行，原表不设软删状态，查询里不得出现 status != 'deleted' 之类的过滤。★v4.4**
