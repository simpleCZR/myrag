# 企业级 RAG + Agent 系统方案设计 v5.0
> **对齐基线**：commit `144bd22` 之后的代码（`core/db/models.py`、`config/constants.py`、`config/settings.py`、`configs/models.yaml`、`models/factory.py` 逐条核过）。
> **增量对齐**：`37ed42d`——§2.4 SSE 字段与接口、§3.5.1 图、§3.5.5 恢复路径按代码回写；其余章节仍以 `144bd22` 基线为准。
> **文档只记决策、不变量、契约**；列定义、默认值、枚举、目录、依赖版本以代码为唯一事实源（附录 E）。
>
> 相对 v4.4：
> ① **系统定位改为 Agent 为核心**：问答全部经有界循环的 Agent 图，模型自主决定是否搜库、调工具、反问；「先路由再分流」的单跳图作废（§1.1、§1.4-6、§3.5）；
> ② 工业特性补齐：有界循环、检索即工具、检索纠错、人在回路、checkpointer、工具统一注册、步骤级流式、提示词版本化、反馈闭环、LLM 并发闸、轨迹评测、OpenTelemetry；
> ③ 模型分 light/strong 两角色（§2.5）；LangChain 系依赖政策成文（§2.2）；
> ④ `agent_tasks` 标废弃，`tool_calls` 保留为审计；`turns` 增 `status/prompt_ver/feedback/stop_reason`；新建 `memories`（§3.3）；
> ⑤ 红线扩到 29 条（附录 C）；决策记录见附录 D；代码对齐清单见附录 F。
> 特性编号 1-1…10-2 沿用，新增顺延（附录 B）。

---

# 1. 背景与目标（Why）

## 1.1 业务背景与系统定位
企业知识（文档、报告、手册、财务数据、图表）分散在多种格式中，需要一套「知识库问答 + Agent 执行」平台。核心痛点三类：
1. **纯文本 RAG 看不见图和表**：图表类信息被丢弃或 OCR 塞进文本，答非所问；
2. **精确数据问题走向量检索必错**："Q3 营收是多少"这类聚合/精确查询，语义召回-生成路径天然答不准量级；
3. **多轮对话上下文断裂**：按消息条数切窗口把一轮工具调用拦腰截断，导致指代消解失败与幻觉。

**系统定位**：服务本质是 **Agent**。RAG 是 Agent 的能力（以工具形式提供），不是一条固定管线；模型在一轮内自主决定是否检索、调用什么工具、何时反问、何时作答；循环**必须有界**。

**部署定位**：主形态为**单台华硕天选 6 Pro（RTX 40/50 系独显 8~16GB VRAM、32~64GB RAM、NVMe、Windows + Docker Desktop/WSL2）上的 Docker 单机部署**；代码按分布式系统设计，平移到集群时**零代码改动、仅换配置**。

## 1.2 现状问题
| 现状 | 表现 | 量化后果 |
|---|---|---|
| 单一向量检索 | 无 BM25 关键词兜底 | 专有名词/编号类 query Recall@5 通常掉 10~20 个百分点 |
| 固定 size+overlap 切块 | 切断表格、标题、图文关联 | 图表类问题基本不可答 |
| 无幂等/级联设计 | 重跑产生重复向量、删文档留孤儿 | 向量库污染，Top-K 被垃圾挤占 |
| 单链路无降级 | 外部依赖故障即全站不可用 | 系统故障率 ≈ 各依赖故障率之和 |
| 固定管线问答 | 每问必检索，不判断是否需要 | 闲聊与知识问答延迟、成本同价；多步需求做不了 |
| 无评测集 | 多模态/Text2SQL/工具选择盲开 | 上线后才发现答错，无量化归因 |

## 1.3 项目目标（可量化）
| 目标 | 指标 | 达标手段 |
|---|---|---|
| 检索质量 | golden_set 上 Recall@5 ≥ 85% | 混合检索+RRF+重排+查询改写 |
| 工具选择准确率 | golden_set 上 ≥ 90%（该调的调对、不该调的不调） | 工具描述+提示词+评测校准 |
| 精确数据问答 | Text2SQL 与 golden_sql 行级一致率 ≥ 95% | 三道护栏+schema linking |
| 图片可答率 | 命中图问题中"可回链+内容可引用" ≥ 80% | 四表示入库+多模态回答 |
| 延迟（单机档） | 首个事件 P95 < 2s；无工具轮 P95 < 3s；单次只读工具轮 P95 < 6s；检索段 P99 < 1s | SSE 流式+并行召回+重排超时退回+决策用轻模型 |
| 并发（单机档） | 5~20 QPS 实测基线 + 5 并发入库（集群档 200 QPS/50 并发） | 队列削峰+GPU 信号量串行+LLM 并发闸 |
| 可靠性 | 任一外部依赖故障全量降级可用；循环触顶不报错；数据不丢可恢复（RPO≤24h 快照，RTO≤10min） | 两层降级+强制收尾+三写幂等+快照自愈 |
| 安全 | 跨租户访问拦截 100%；护栏负例拦截 100%；写类工具 100% 经人批准 | 五面隔离+RLS fail closed+HITL+评测强制 |
| 成本 | 单问题平均 token 消耗较固定管线基线降 ≥ 30% | 语义缓存+上下文预算+模型分级 |

## 1.4 非目标（Non-Goals）⚠️
1. **不做知识图谱/GraphRAG**：成本高收益不明，后续单独立项；
2. **不做多向量 late-interaction**（ColQwen/ColPali）：Chroma 单向量组合不承载，预留换 Milvus 后评估；
3. **不做实时增量同步**：更新走"上传即重入库"；
4. **不做多语言知识库**：解析/分词/embedding 按中英文优化；
5. **不做段落级权限**：权限粒度到知识库级；
6. **不做无上限的自主规划**：Agent 允许循环，但**必须有界**（步数、超时、预算、墙钟，§3.5.3），触顶强制收尾；不追求跨天、跨会话的长程自主任务；
7. **不做模型训练/微调**：全部用现成模型；
8. **不做跨租户数据共享**：严格隔离无共享空间；
9. **单机档不承诺 HA**：追求**可恢复性**（附录 A）；高可用在集群档才生效。

## 1.5 事实源原则
每个事实只有一个家。能被代码表达的事实（DDL、枚举、默认值、目录、依赖版本、错误码、事件名）**本文档不抄写**，只指向代码（附录 E）；本文档只写不变量、流程、决策和红线。代码与文档冲突时，**先查代码确认是不是 bug，不是则以代码为准改文档**。

---

# 2. 总体架构（How - 宏观）

## 2.1 架构图（分层 + 部署）
```
┌──────────────────────────── 接入层 ────────────────────────────┐
│ Nginx → Vue 3 前端（Chat/KB/Document/Session/Trace/Settings 六视图） │
└────────────────────────────────┬───────────────────────────────┘
┌──────────────── 应用层（api / worker，代码无状态）──────────────┐
│ FastAPI api：routes + middleware(auth/logging/trace_context/guardrails) │
│ 上传：校验→对象存储→PG 建行→提交→enqueue→返回 doc_id（亚秒级）        │
│ 问答：鉴权→chat_service→LangGraph Agent 图（有界循环）→SSE 流式回吐  │
│ worker（单机 1 个）：消费队列→indexer 三写→状态机回写；reconcile 定期回收 │
│ GPU 资源管理：全局 GPU 信号量=1（embedding/OCR/rerank 串行）+模型懒加载 │
└───────┬────────────────────────────────────────┬────────────────┘
┌───────▼──────── 数据层 ──────────────┐ ┌───────┴───── 模型层 ──────┐
│ PostgreSQL 15（业务表/全文检索/RLS 兜底/ │ │ Docling/MinerU 解析(CPU)     │
│  Agent checkpoint/长期记忆/trace/审计）│ │ PaddleOCR / bge-m3 / reranker │
│ Chroma（text/visual 双 collection）    │ │  →GPU（懒加载）              │
│ Redis（缓存/语义缓存/限流/熔断/队列）  │ │ VLM caption/图答 → API       │
│ ObjectStorage（local/MinIO/S3）       │ │ CLIP·SigLIP →GPU             │
└──────────────────────────────────────┘ │ LLM light/strong + fallback  │
                                         └─────────────────────────────┘
```

**三条红线（7-1）**：无状态（api/worker 不持状态，全落 PG/Redis/对象存储/Chroma/checkpoint）；异步优先（全异步 I/O，CPU 密集的视觉/OCR/TSR 交 worker）；全链路幂等（一切写入以确定性 id 为键可安全重放）。

**部署形态（7-5，单机为主）**
| 维度 | 单机（主形态） | 集群（演进形态） |
|---|---|---|
| 适用 | 开发验证/演示/个人与团队知识库 | 高并发/生产/多租户上云 |
| 组件 | `docker-compose.single.yml` 一键全栈；**Uvicorn 1 worker**（`runtime.api_workers`；GPU 模型在进程内，多 worker 会复制模型）；worker×1；Chroma 嵌入式；storage/ 本地根 | api/worker 多副本+外置 PG/Redis/MinIO+K8s/Nginx LB；Chroma 服务端或 Milvus |
| GPU | 独显直通（CUDA on WSL），串行信号量+懒加载 | GPU 节点池/推理服务，或全部走 API |
| HA | ❌ 不承诺，✅ 可恢复性 | ✅ 多副本+LB+降级链 |
| 平移保证 | **同一套代码，仅换 compose 与 yaml 配置档**（红线 21） | |

## 2.2 技术选型（含备选对比）
**框架**
| 选型 | 理由 | 备选与取舍 |
|---|---|---|
| Python 3.11+ | AI/解析/embedding 生态最全 | Go/Java：生态差距大，否 |
| FastAPI + Uvicorn | ASGI 原生异步，SSE 支持好，Pydantic 校验；FastAPI 只做服务层，不参与编排 | Flask（同步不合）、Django（过重） |
| LangGraph | 状态图表达循环/条件分支/中断恢复；checkpointer 原生支持 | 裸写状态机：中断恢复、回放全要自造；LangChain `AgentExecutor`：边界不可控，不用 |
| langchain-core | 只用其原语：messages、tools、runnables、`BaseChatModel` | `langchain` 元包：不引 |

**LangChain 系依赖政策**
- 只允许三类包：`langgraph`、`langchain-core`、provider 包（如 `langchain-openai`，只能出现在 `core/models/providers/` 内）；
- 版本：只设下界，不设上界；**精确版本由锁文件冻结**（Docker 构建时生成并提交）；
- 高层封装（`create_*_chain`、prebuilt agent 等）不绝对禁用，但红线 28：不得绕过 trace、降级矩阵、工厂；默认自写节点。

**存储**
| 组件 | 选型 | 备选对比 |
|---|---|---|
| 向量库 | **Chroma**（单机嵌入式/集群服务端）/ **Milvus**（仅集群档启用） | FAISS：无服务化/无过滤，否；pgvector：HNSW 过滤弱，否 |
| 主库 | **PostgreSQL 15**：业务表+tsvector+jieba 承载 BM25+RLS+Agent checkpoint+长期记忆 | MySQL：无 RLS/中文全文弱；MongoDB：事务弱 |
| 缓存/队列 | **Redis**：语义缓存+限流+熔断状态+队列 broker | RabbitMQ/Kafka：为削峰单独引 MQ 不值 |
| 对象存储 | ObjectStorage 抽象（local/MinIO/S3） | 直接落盘不可 |
| 队列抽象 | LocalQueue/RedisQueue 双实现，接口一致 | — |
| Agent checkpoint | LangGraph `AsyncPostgresSaver`，独立 schema | Redis saver：重启丢状态，不用 |

**模型能力默认选型**（均为可换 provider，事实源是 `configs/models.yaml`）
| 能力 | 默认 | 运行位置 |
|---|---|---|
| LLM light（决策/改写/分级/摘要） | glm-4-flash（API） | API |
| LLM strong（最终作答） | glm-4-flash（API，当前同上） | API |
| 文档解析 / OCR | Docling / MinerU；PaddleOCR | CPU / GPU 懒加载 |
| 文本 embedding | bge-m3 | GPU 常驻 ~2GB |
| Reranker | bge-reranker-v2-m3 | GPU 懒加载 ~1GB |
| 视觉 embedding | CLIP / SigLIP（全局单向量） | GPU |
| VLM caption/图答 | Qwen-VL-Max / GPT-4o（API）；离线可选本地 Qwen2.5-VL-7B 量化 | API / GPU |
| BM25 分词 | jieba 预分词 → PG tsvector | CPU |

## 2.3 模块划分与依赖
| 模块 | 目录 | 职责 | 依赖 |
|---|---|---|---|
| M01 配置 | core/config/ | settings 唯一事实源（env>yaml>default 三级覆盖）、降级开关、检索参数、`agent` 运行参数、资源档、models.yaml 装配+启动自检 | — |
| M02 数据库 | core/db/ | engine/models/tenant_ctx/迁移；**DDL 唯一事实源** | M01 |
| M03 RAG核心 | core/rag/ | 检索、切块、embedding、向量库、GPU 管理、加载、提示词组装、问题改写、`knowledge_search` 工具实现 | M01/M02 |
| M04 模型工厂 | core/models/ | factory + providers（一 provider 一文件，导出 `build(cfg)`） | M01 |
| M05 Agent图 | core/agent/ | LangGraph 状态图、节点、prompts（带版本）、checkpointer 接线；**只编排** | M03/M06/M07 |
| M06 工具与MCP | core/mcp/ | **统一工具注册**（内置 + MCP）、权限矩阵、MCP client/executor、审批登记 | M01/M07 |
| M07 Trace | core/trace/ | tracer/span/exporters（OTel 等）/retention | M01/M02 |
| M08 服务层 | core/services/ | auth/documents/kb/recycle/reconcile/chat/trace；待建：session/session_file/image | M03/M05/M07 |
| M09 API层 | app/api/ | routes+deps+errors+middleware | M08 |
| M10 工具 | core/utils/ | logger/ids/hash/retry | — |
| M11 前端 | frontend/ | 六视图 | M09 |
| M12 部署 | deploy/ | compose 单机+集群、Dockerfile×2、nginx、备份/恢复脚本 | 全部 |
| M13 护栏 | app/guardrails/ | BudgetGuard/CircuitBreaker/ContextBudget/SemanticCache/LLM 并发闸 | M01 |
| M14 测试评测 | tests/ | UT/集成/E2E + golden_set.jsonl + 轨迹评测 | 全部 |
| — 记忆 | core/memory/ | 会话摘要、长期记忆（6-5） | M02/M05 |

**边界纪律**：`core/rag/` 只放知识检索；`core/mcp/` 只放工具注册与外部工具；Agent 节点只编排，不直接访问 DB/模型；**任何代码不得感知部署形态**（红线 21）。
目录结构与进度**不在本文档维护**，以仓库为准。

## 2.4 数据流（核心链路）
```
上传流：api 校验 → 对象存储原件 → PG(documents: uploading) → 提交事务 → enqueue → 200{doc_id}
        worker 消费 → 解析(loader) → 图片/表格分流 → chunker → 三写入库 → 状态机回写
        （先提交再入队：同进程 LocalQueue 下 worker 可能早于提交取到任务）
删除流：api 校验角色与归属 → 处理中拒绝(40901) → 行快照入 recycle → 清派生数据（失败记 failures 不阻塞）→ 硬删本行
删知识库：每篇文档各留一份快照后删除，再删库行；有文档处理中一篇不动(40901)
reconcile：启动时把停在中间状态的文档重新入队；定期清到期回收站快照与孤儿

问答流（全部经 Agent 图，§3.5）：
  api(JWT) → chat_service.start_turn（建 turn、取历史）
  → session_node → agent_node(决策模型+工具) ─┬─ 作答(answer_model) ───→ memory_node → END
                                             ├─ ask_user ────────────→ memory_node → END   route=clarify
                                             └─ 调工具 → [写工具: approve 中断] → tool_node → agent_node（计步循环）
  knowledge_search 工具内部：condense → sub_query(≤4) → classify_route → 并行召回
        → RRF → rerank(GPU 信号量串行) → [grade(默认关)] → 父块扩展 → 返回带引用的上下文
  memory_node 落 turn/tool_calls/trace → turn_end

工具审批流（HITL）：tool_node 遇写工具只记 pending_approval → approve_node interrupt() → SSE interrupt 事件 → 人批准/拒绝（POST /api/v1/chat/{turn_id}/approve，动作写 audit_logs）→ Command(resume) → checkpoint 恢复 approve_node：批准则由它执行工具（同一套节点超时），拒绝则记 skipped 并把原因作为观测交回 → agent_node
```

## 2.5 模型底座工厂与配置驱动换底座
### 2.5.1 设计原则：改配置即换底座
全系统所有"外部能力"（LLM、VLM、embedding、reranker、OCR、解析器、向量库、对象存储、队列）**不允许在业务代码里出现具体厂商/实现的名字**。业务代码只依赖抽象接口，实例由工厂按 `configs/models.yaml` + env 装配。

| 层级 | 抽象接口 | 可换底座（provider） |
|---|---|---|
| LLM（流式） | `LLMClient.chat_stream(messages, **kw) -> AsyncIterator[token]`；用量回填 `last_usage` | bigmodel / openai / deepseek / ollama / fake(仅测试) |
| LLM（图用） | LangChain `BaseChatModel`，由同一 provider 适配出来，与上一行共用配置 | 同上 |
| VLM | `VLMClient.caption(image, prompt) / answer(image, text, prompt)` | bigmodel-vl / openai / local / fake |
| 文本 embedding | `TextEmbedder.embed(texts) -> vectors`（含 `model_ver`） | local(bge-m3) / api / fake |
| 视觉 embedding | `VisualEmbedder.embed(images) -> vectors` | local(clip/siglip) / fake |
| Reranker | `Reranker.rerank(query, docs) -> ranked` | local / api / fake；未配置 = None |
| OCR / 解析器 | `OCREngine.recognize` / `Loader.parse(data, filename) -> list[dict]`（无对应解析器抛 `UnsupportedFileError`） | paddleocr / none；docling / mineru / fake |
| 向量库 / 存储 / 队列 | `VectorStore` / `ObjectStorage` / `Queue` | chroma / milvus；local/minio/s3；local/redis |

`fake` provider 只用于单元测试，生产配置禁止使用。

**模型分级（9-8）**：`llm` 分 `light` 与 `strong` 两个角色，**各带独立的 `fallback_chain`**。Agent 决策步、改写、分级、摘要用 light；最终作答与长推理用 strong。只配置一个角色时两者共用。当前两者均为 glm-4-flash；分级的意义在于换配置即可降成本，不改代码。

**红线 23**：业务代码 import 不到任何 provider 具体类（含 LangChain 的厂商模型类）；`if provider == "..."` 只允许出现在 factory 目录内。判定标准：**换模型 = 只改 models.yaml + 重启，业务代码零 diff**。

### 2.5.2 工厂装配与一致性约束
1. **统一入口**：`core/models/factory.py` 按 capability 键装配单例，提供 `get_llm(role="strong")` / `get_chat_model(role)` / `get_vlm()` / `get_text_embedder()` / `get_reranker()` / `get_loader()`；缺配置、缺 `api_key_env`、装配失败 → 返回 `None` 并记入缺失原因，`capability_report()` 可查，**不启动失败**；`reset_for_test()` 供测试重置；
2. **本地模型统一走 gpu_manager**（§3.4.7）：provider 为 local 且 device:gpu 的能力，获取实例必须经 GPU 信号量+懒加载通道；
3. **embedding 一致性**：`model_ver` 同时写进 collection 名与 chunk metadata，检索侧校验一致，不一致即拒检并提示重建；
4. **降级语义统一**：capability 缺失/故障走 §3.4.5 降级矩阵，工厂只报缺失，不负责兜底；
5. **LLM 并发闸**：所有 LLM 调用（含图节点与工具内部）经工厂出口的 `asyncio.Semaphore(agent.llm_max_concurrency)`，排队超时按模型故障处理；
6. **目录落位**：`core/models/`（factory.py + providers/，一 provider 一文件）；业务模块只消费工厂接口；
7. **测试（M14）**：架构守卫 UT 断言业务目录（`core/services`、`core/rag`、`core/agent`、`app/api`）的源码不出现 `models.providers` 引用；FakeLLM/FakeEmbedder 跑同一 golden_set，结果结构一致。

## 2.6 Agent 运行时总览
详细设计见 §3.5。三条总原则：
- **模型做决定，代码守边界**：是否检索、调哪个工具、何时反问由模型决定；步数、超时、预算、权限由代码硬性约束；
- **turn 是基本单位**：一轮问答 = 一次图执行 = 一个 checkpoint 线程；跨轮历史从 `turns` 表重建，checkpoint 只服务于中断恢复与轮内重放；
- **中间步骤不发 token**：中间步骤只发 `step / tool_call / tool_result`，只有最终作答的文字进 `token`。

---

# 3. 详细设计（How - 微观）

## 3.1 核心流程时序
**文档入库（含三写一致性）**
```
api → storage.put原件 → PG(documents: uploading) → 提交事务 → enqueue → 200{doc_id}
worker: 状态→parsing → loader 解析 → 图片/表格分流 → chunker → 状态→indexing
        → 对象存储(原图) → PG 事务(chunks，tsv 生成列随 chunk 同事务生效)
        → Chroma(upsert) → 成功: indexed | 部分失败: partial(failed_items 可重放) | 整体失败: failed
reconcile: 启动时重入队中间状态；每日扫孤儿 → dry-run 报告 → 幂等清理
```
`chunks.tsv` 由 PG 从 `content_seg` 派生，应用层不写全文索引。

**问答（一轮 = 一次有界图执行）**
```
前端 → api(JWT) → chat_service.start_turn → session_node → agent_node
  → (按需) knowledge_search → 检索结果作为工具观测返回 → agent_node
  → … 循环至作答 … → answer_model 流式生成 → token 事件 → memory_node → turn_end
任一环节故障 → 降级矩阵 → trace 记 degraded → SSE degraded 事件
```

## 3.2 接口设计
统一约定：JWT Bearer 认证；响应包 `{code, message, data}`；分页 `page/page_size`；所有资源按 tenant 隔离；限流按 **tenant+user 双维度**。`deps.py` 负责每请求一个 session、`set_tenant`，以及校验入参 `kb_id` 属于当前租户。角色：admin / member / readonly。Agent 未指定 `kb_id` 时自行选库，工具层同样先在 RLS 会话校验归属。

**文档与知识库接口**（入参出参以路由与 schemas 为准，此处只记规则）
| 接口 | 规则 |
|---|---|
| auth login / refresh | 登录换 token、刷新 |
| GET /api/v1/kb，GET /api/v1/kb/{id} | 任何已登录角色；别的租户的库 40401 |
| POST /api/v1/kb | 仅 admin；建库固化当前向量模型版本；向量模型未配置 50301；同租户重名 40001 |
| DELETE /api/v1/kb/{id} | 仅 admin；每篇文档各留快照后删除；有文档处理中 40901（data 带 doc_ids），一篇不动 |
| GET /api/v1/documents | 任何已登录角色（含 readonly）；kb_id 归属先在 RLS 校验 |
| POST /api/v1/documents | admin/member；检查顺序：角色→库归属→解析器→向量模型版本→类型→大小；类型/大小/空文件 40002；版本不一致 40001；未配置 50301；同库同内容未 force 40901；force=true 重建已有文档；队列满 42901 整单撤销 |
| GET /api/v1/documents/{id} | 详情含 status、error_msg、failed_items |
| DELETE /api/v1/documents/{id} | 仅 admin/member；处理中 40901（data 带 status）；流程见 §3.6 |
| POST /api/v1/documents/{id}/reindex | 子项级重放（待建） |

**Agent 相关接口**
| 路径 | 方法 | 入参 | 出参 |
|---|---|---|---|
| /api/v1/users | GET/POST/PATCH | — | 用户管理（RBAC） |
| /api/v1/admin/maintenance | POST/GET | on(bool) | 开关入库队列（备份前置）；关闭期间上传 50301 |
| /api/v1/admin/reconcile | POST | dry_run? | 孤儿扫描报告（暂缓） |
| /api/v1/chat | POST | session_id?, query, kb_id?, stream | SSE 事件流，经 Agent 图（§3.5）；**决策 A（3d-5）**：RAG 直答路径退役，检索由 knowledge_search 工具做 |
| /api/v1/chat/agent | POST | 同上 | `/api/v1/chat` 的别名（旧路径保留） |
| /api/v1/chat/{turn_id}/approve | POST | approve(bool), comment? | 恢复被中断的轮次，返回新的 SSE 流（9-3） |
| /api/v1/sessions，/sessions/{id} | GET/POST/PATCH/DELETE | kb_id, title；status(archive) | 会话列表/归档/级联清理（含 checkpoint） |
| /api/v1/sessions/{id}/turns/{turn_id} | DELETE | — | 撤销整轮（清 tool_calls 与 checkpoint，保留 trace） |
| /api/v1/turns/{turn_id}/feedback | POST | rating(up/down), comment? | 反馈入库（10-1） |
| /api/v1/session-files | POST | session_id, file, mode(temp/ingest) | file_id |
| /api/v1/images/{id}/raw | GET | — | 302 签名 URL（鉴权回链） |
| /api/v1/trace/{run_id} | GET | — | span 树（kind/degraded/token/steps） |
| /api/v1/debug/retrieval | POST | query, kb_id | 各路召回原始得分+RRF/rerank 序对照 |
| /api/v1/system/degrade | GET | — | 能力开关+降级率+循环触顶率+工具成功率+GPU/模型状态 |

**SSE 事件协议**（事件名事实源 `core/config/constants.py::SSEEvent`，已全部加入）
| event | data 结构 | 说明 |
|---|---|---|
| step | `{index, max_steps}` | 一轮里的一步（9-5）；一次工具往返计 1 步，首个事件固定 `index=0`（`run_turn` 发） |
| tool_call | `{call_id, name, args_masked}` | 决定调工具；参数脱敏（新增） |
| tool_result | `{call_id, name, status, preview}` | 工具返回摘要，全文在 trace；`status ∈ ok/failed/skipped`（skipped = 审批被拒，原因在 `error`），preview 截断 200 |
| interrupt | `{call_id, name, args_masked, reason, expires_at}` | 等待人批准（9-3）；`reason` 固定 `approval_required` |
| sub_query | `{queries[]}` | 拆解出的子查询 |
| citation | `{type, chunk_id, doc_id, page, section?}` | 引用来源；图片回链另带 image_id |
| table_result | `{table_name, columns[], rows[], sql_masked, row_count}` | Text2SQL 结果 |
| token | `{text}` | 最终作答增量 |
| degraded | `{reason, fallback}` | 降级提示 |
| turn_end | `{turn_id, session_id, token_in, token_out, steps, tools_used[], stop_reason, route}` | 轮结束；`steps` 是步数（计数），`tools_used` 是本轮调过的工具名（去重） |
| error | `{code, message}` | 失败 |

`stop_reason ∈ final | forced | interrupted | failed | cancelled`。`tool_call.args_masked` 来自节点脱敏后的 `steps`，AI 消息上的原始 `args` 不出网。

**错误码**：现有值以 `app/api` 的错误模块为准（`constants.ErrorCode` 只是防循环依赖的占位）。本设计新增两个，待加入：
| code | HTTP | 含义 |
|---|---|---|
| 40902 | 409 | 该轮不在等待审批（已结束/已处理） |
| 50004 | 500 | Agent 轮次异常中止（不可恢复） |

## 3.3 数据模型（不变量；列定义以 `core/db/models.py` 为准）
所有租户业务表含 tenant_id（库端约束 `tenant_id <> ''`）；PG 开 RLS（FORCE ROW LEVEL SECURITY + tenant 会话变量，业务连接用非 owner 角色）。写入的 tenant_id 只由 `core/db/tenant_ctx.py` 在 session flush 时统一加盖，业务代码不得手填；没有租户上下文时不得回退为无租户会话。**例外**：LangGraph checkpoint 表由框架管理、不受 RLS 保护，隔离靠线程 id 前缀（红线 25）。

**现有实体与不变量**
| 实体（表名） | 关键不变量 |
|---|---|
| users | 用户名全局唯一（租户只隔离数据）；`role ∈ admin/member/readonly` |
| knowledge_bases | 建库固化 `embed_model_ver`（红线 10）；`UNIQUE(tenant_id, name)` |
| documents | 状态 `uploading→parsing→indexing→indexed / partial / failed`，**没有 deleted 状态**；`failed_items [{type,id,reason,retry_count}]`；`kb_id` 只指向一个库，查重范围是「同一知识库内同 content_hash」 |
| chunks | `id` 确定性：`deterministic_uuid(doc_id, kind, text_offset 起点, content)`，由 `text_chunker` 赋值（红线 11）；内容或位置变了 id 就变，所以更新必须走重建；**分 `kind ∈ parent/child`**，`UNIQUE(doc_id, kind, seq)`，子块用 `parent_seq` 指向父块；`content_seg` 由 `content` 派生（监听器，内容不变不重算）；`tsv` 是生成列，**只对 child 生成**，父块恒为空；`chunk_type ∈ text/table/image_ref`；向量本体在 Chroma，collection = `rag_{model_ver}`，id = chunks.id |
| sessions | `user_id` 删用户置空不删会话 |
| turns | `UNIQUE(session_id, seq)`；`route` 用 `TurnRoute ∈ rag/structured/agent/chitchat/clarify`，**这是意图层的值**，检索层的 semantic/precise/hybrid 不存这里；`degraded JSONB{items}`、`citations JSONB`；`answer` 为空表示未完成 |
| tool_calls | 一行一次工具调用；`status ∈ running/ok/failed/skipped`；**审计用，不用于恢复**；删 turn 级联删。同一 turn 内 `seq` 唯一目前没有库端约束，第 2 步迁移补 `UNIQUE(turn_id, seq)` |
| traces | `turn_id` 删 turn 置空（保留 trace）；`trace_id` 贯穿一次请求；保留 `trace_retention_days`（默认 30） |
| schema_registry | 登记的是**业务库表**：`table_name + dsn_alias`（引用业务库 DSN 别名）+ `owner_dept`（部门级权限）+ `columns`；`UNIQUE(tenant_id, table_name, dsn_alias)`；`enabled` 开关。**不是**文档里抽取的表 |
| audit_logs | `user_id` 删用户置空；`action` 如 login/upload/delete/query；**审批动作（approve/deny）必须落这里** |
| recycle | **唯一删除通道**：删除一律走服务层——先把原行快照写入本表（`source_table/source_pk/row_snapshot/deleted_by`），再删原行；原表没有软删状态，任何查询不需要过滤 deleted；到期由 reconcile 清除（`recycle_days` 默认 7） |
| agent_tasks | 已建但**废弃**（D3）：有界循环以 turn 为单位，不再需要跨 turn 任务；第 2 步迁移删表并删 `turns.agent_task_id` 外键（附录 F） |

**待建实体**
| 实体 | 关键不变量 |
|---|---|
| image_records | 属文档；`caption_status / ocr_status ∈ ok/failed`；原图在对象存储，PG 只存 key；pHash 去重 |
| 文档表格（抽取表登记 + 行数据） | 属文档；`table_status ∈ ok/degraded`；与 `schema_registry`（业务库表）是两回事；Markdown 兜底 |
| memories | 长期记忆：`scope(user/session/kb)`、`kind(fact/preference/summary)`、`source_turn_id`；受 RLS（6-5） |
| Agent checkpoints | LangGraph 框架表，独立 schema；线程 id = `{tenant_id}:{session_id}:{turn_id}`；随 turn 删除 |

**`turns` 待增列**（第 2 步迁移）：`status`（`running/waiting_user/completed/failed/cancelled`，`waiting_user` 专为 HITL）、`prompt_ver`、`feedback JSONB`、`stop_reason`。

## 3.4 RAG 与多模态能力
### 3.4.1 多模态摄入
**图片线（2-1/2-2/2-3）**——一张图四种表示，原则「Chroma 找图、PG 管图、对象存储存图」：
| 表示 | 用途 | 存储 |
|---|---|---|
| 原图二进制 | 回链展示、喂多模态 LLM | 对象存储 `{doc_id}/{image_id}.png` |
| VLM caption | 语义检索+进上下文 | Chroma(text)+PG |
| 全局视觉单向量 | 以图搜图、跨模态召回 | Chroma(visual) |
| OCR 文本 | 图内精确文字/数字 | PG |

管道：`image_filter`（pHash 去重+尺寸阈值 64×64+去装饰）→ `classifier`（chart/table 图→表格线；其余→caption 线）→ caption+视觉向量+OCR 三处落库。**caption 失败按失败处理（4-6）**：重试 3 次标 failed 不写脏 caption，原图/向量/OCR 照常入库仍可召回。

**表格线（2-4/2-5）**——结构化+语义双写：TSR→文档表格登记+行数据；行组带表头+单位→Chroma；Markdown 兜底；大表靠 SQL 聚合不塞全表。

### 3.4.2 chunk 策略（3-1~3-4）
1. **结构化感知切分**：按标题层级/段落/版面切，不切断标题/表格/占位符；带 `header_path/page_no/page_end/section_id`；无结构退化 512/64；
2. **parent-child**：子块 256 检索 / 父块 1024 生成（`kind` 列）；
3. **占位符按位回插**：按 `text_offset/text_length` 回插；
4. **模型版本锁定**：collection 名内嵌模型标识，换 embedding=新 collection 全量重建。

### 3.4.3 检索链路（`knowledge_search` 工具内部，1-1~1-10）
- **三路并行召回（1-2/1-3）**：文本向量+视觉向量+BM25 并行 `gather(return_exceptions=True)`，任一路挂跳过；RRF `score(d)=Σ 1/(k+rank_i(d))`（1-1，`retrieval.rrf_k` 默认 60）；
- **condense（1-6）**：最近 N 轮+当前 query→standalone_query；无历史直通不调模型；失败回退原 query；开关 `degrade.enable_query_rewrite`；
- **sub_query（1-7）**：拆原子子查询≤4，各自走 classify_route；失败不拆解；发 `sub_query` 事件；
- **classify_route（1-5）双层**：规则快判（聚合/比较/排序/数值单位→precise；开放疑问/问图词→semantic；双强→hybrid）+ 轻量 LLM（confidence<0.6 保守 hybrid）；LLM 挂回退规则，再兜底 semantic。**它决定「怎么检索」，「是否检索」由 Agent 决定**；
- **BM25（PG 全文，只读）**：查 `chunks.tsv`（只有 child 有值），`documents.kb_id` 永远参与过滤；查询词与索引用同一个 `segment()`（`fts_segmenter` 选 jieba 或不分词），`fts_lang_config` 必须与建索引一致；`to_tsquery` 的词元全部来自分词器并加引号转义；返回的 `SearchHit.id = chunks.id`，RRF 才能跨路去重；异常由 `HybridRetriever` 记为 `fts_failed`；
- **Cross-Encoder 重排（1-4）**：`retrieval.enable_rerank` 默认开，请求级可覆盖；候选上限 `rerank_pool`；过 GPU 信号量；未配/失败/超时保持 RRF 序并记降级（显式关掉时不记）；
- **检索纠错 grade（1-10，默认关）**：新增开关 `retrieval.enable_grader`；light 模型给 top-k 打 `correct/partial/incorrect`；`incorrect` 时**至多一次**改写后重检，仍差则如实告知；**golden_set 证明有收益再默认开**；
- **父块扩展 + prompt 组装（1-9）**：子块命中扩父块，`prompt_assembler` 组装文本+原图+表格，来源标记；
- **Text2SQL（1-8）三道护栏**：只读单条 SELECT；白名单∈`schema_registry`（`enabled` 且 tenant/部门权限通过）；强制 LIMIT+statement_timeout。schema linking 先行，结果列带单位；执行失败跳过精确路。

**向量库租户策略**：共享 collection（`rag_{model_ver}` / 视觉同名规则），metadata 不含 tenant_id，只含 `kb_id/doc_id/chunk_type`；**所有检索必带 kb_id 过滤，空过滤直接拒绝**；租户边界在 PG 一侧，传入检索的 `kb_ids` 必须先在 RLS 会话中校验归属；策略由 `vectorstore/tenant.py` 统一收口。单租户升格独立 collection 后置（红线 24）。

### 3.4.4 一致性与级联（4-1~4-5）
- **三写幂等（4-1）**：确定性 id，三处全 upsert/覆盖写；重跑 N 次不重复；
- **写入顺序**：对象存储→PG 事务→Chroma（最后写，失败标 partial）；每日扫三类孤儿幂等清理，dry-run 先报告；单机档**进程启动时先跑一轮**，并把中间状态文档重入队；
- **删文档级联（4-3，先派生后源）**：快照入 recycle → 清派生数据（文本向量、分块、原件；视觉与表格模块建成后接入同一级联）→ 硬删本行（chunks 随外键级联）；某步失败继续并记入返回值 failures，不阻塞；
- **更新=重建（4-4）**：同库同 content_hash 未 force 时拒绝（40901）；force=true 对已有文档重建，不新建行；
- **子项级重放（4-5）**：`POST /reindex` 按 scope=doc/image/table/chunk 粒度只补失败子项。

### 3.4.5 降级与成本护栏（5-1~5-8）
**两层降级叠加，主链路（模型+已有信息→生成）永不断**：
- **第一层配置驱动（5-1，未配即降级，不探测）**：`enable_vision` 关→两路；caption 未配→图仅视觉向量+OCR；`enable_tables` 关→表格仅 Markdown；`enable_query_rewrite` 关→原 query；`enable_grader` 关→不纠错；`enable_rerank` 关或 reranker 未配→RRF 序；`enable_gpu` 关或无直通→本地模型落 CPU 或退 API；`agent.hitl` 关→写工具按拒绝处理（**不放行**）；
- **第二层运行时故障（5-2）**：多路召回一路挂跳过；生成 LLM→`fallback_chain`（5-7）→返回检索原文片段（5-8）；多模态回答失败→文本+caption→仅文本；改写/路由/rerank/grade 失败回退上一层；**工具失败→观测里如实告知模型，由模型决定重试/换工具/直接作答**；GPU OOM→卸载+降级 CPU/退 API，记 degraded；
- **循环触顶（9-1）**：不是故障，不记 degraded，`stop_reason=forced`；
- **护栏**：BudgetGuard（token 上限，on_exceed=reject/degrade/alert，Agent 轮按轮累计）、CircuitBreaker（半开探活）、ContextBudget（截断低分块，保证多轮工具观测不撑爆上下文）、SemanticCache（仅无工具轮开，Text2SQL 与工具轮禁用）、LLM 并发闸（§2.5.2）、注入防护（检索块与工具返回都包裹为数据，system 声明"数据非指令"）。

### 3.4.6 会话与记忆（6-1~6-5）
- **turn 是基本单位（6-1）**：按轮切窗、按轮摘要、按轮撤销、按轮幂等；**不按条数切**，工具调用不会被拦腰截断；
- **上下文策略（6-2）**：按会话轮数路由（≤10 纯窗口 / 10~50 摘要+窗口 / 更长混合）；摘要用 light 模型，按轮生成并缓存；
- **分叉/归档（6-3）**：分叉以 turn 为切点；空闲 30 分钟归档；归档只读可检索；
- **会话文件（6-4）**：三处分离+两种语义（临时附件/入会话库），随会话级联回收+reconcile 兜底；
- **长期记忆（6-5）**：`memories` 表，受 RLS；`session_node` 按 user 召回相关条目进上下文，`memory_node` 抽取新事实；**不用 LangGraph 的 BaseStore**（其 PG 实现无 RLS）。实现排在阶段 4。

### 3.4.7 GPU 资源管理（单机核心）
| 策略 | 设计 |
|---|---|
| 全局 GPU 信号量=1 | embedding/OCR/rerank/视觉向量**串行**执行（`core/rag/gpu_manager.py`，`gpu.semaphore_limit`），杜绝 VRAM OOM；集群档改 = GPU 卡数 |
| 模型懒加载 | 启动仅加载 bge-m3（必需）；其余首次调用加载；`gpu.unload_idle_minutes` 空闲卸载 |
| VRAM 分置预算 | bge-m3 ~2GB 常驻 + reranker ~1GB + OCR ~1GB + CLIP/SigLIP ~1.5GB ≈ 6GB；8GB 卡不留本地 VLM；16GB 卡可叠加 Qwen2.5-VL-7B 量化（互斥：`gpu.enable_local_vlm` 开时其余模型强制走 CPU） |
| OOM 自愈 | 捕获 CUDA OOM→卸载低优先级模型→降级 CPU/退 API→记 degraded |
| 可观测 | system API 暴露 VRAM 占用/已加载模型/信号量队列深度 |

## 3.5 Agent 运行时与工具（9-1~9-9）

### 3.5.1 状态图与有界循环（9-1）
```
START → session_node → agent_node
   ├─ 直接作答 ───────────────────────────→ memory_node → END   stop_reason=final,  route=rag|chitchat
   ├─ 调 ask_user 工具 ───────────────────→ memory_node → END   stop_reason=final,  route=clarify
   ├─ 调只读工具 → tool_node → agent_node                                计步循环
   └─ 调写工具 → approve_node ── interrupt()
         ├─ 批准 → approve_node 执行工具 → agent_node
         └─ 拒绝 / 超时 → agent_node（观测里写明被拒及原因）

四道边界任一触发 → finalize_node（去掉工具，「据已有信息作答，并说明未完成部分」）
                 → memory_node → END   stop_reason=forced
不可恢复异常 → memory_node → END        stop_reason=failed + error(50004)
```
- **route 由本轮实际调用的工具决定**：`knowledge_search`/`image_lookup` → rag；`table_query` → structured；外部 MCP 工具 → agent；`ask_user` → clarify；未调任何工具 → chitchat。一轮里调了多类工具时按 structured > agent > rag 的优先级取一个。
- **两种模型配置**：`agent.decision_model`（默认 light）驱动 `agent_node` 的每一步决策——调工具、反问、还是作答；`agent.answer_model`（默认 strong）只在**最终作答**时使用。当前两者都是 glm-4-flash。
- **反问是工具**：模型调内置工具 `ask_user(question)` 即结束本轮，比判断「这段话是不是问句」可靠。
- **强制收尾**：触顶不是错误，`finalize_node` 里 tools 清空，模型只能作答。
- **取代的旧节点**：`intent_node`（由 `agent_node` 取代）、`retrieve_node`/`generate_node`（并入 `agent_node` + 工具）、`archive_node`（归档是会话级 API 操作）。

### 3.5.2 AgentState
```
turn_id, session_id, tenant_id, trace_id          # 标识
query, history, context_summary, recalled_memories # session_node 产出
messages                                          # 本轮内的对话轨迹（模型回答 + 工具观测）
steps, tool_calls[{call_id,name,args_masked,status}] # 计步与审计
citations, table_results, sub_queries              # 工具产出
degraded_flags[], token_in, token_out, prompt_ver  # 观测
stop_reason, route, pending_approval             # 结束与中断状态
```
`messages` 只在一轮内存活；**跨轮历史从 `turns` 表重建**。

### 3.5.3 循环边界（红线 26）
| 边界 | 默认 | 触发后 |
|---|---|---|
| 步数 `agent.max_steps` | 5（一次工具往返计 1 步） | 强制收尾 |
| 节点超时 `agent.node_timeout_seconds` | 30 | 该节点记 degraded，按失败观测返回模型 |
| 轮墙钟 `agent.turn_timeout_seconds` | 120 | 强制收尾 |
| token 预算 BudgetGuard | 按 tenant | degrade → 强制收尾；reject → 结束并报 42201 |

`agent` 配置段为**新增**，默认值以 `core/config/settings.py` 为准。LangGraph 的 recursion_limit 按 **3*max_steps + 6** 设（每步最多含 agent + approve + tool 三个节点，另留 session/finalize/memory 余量），默认 21。

### 3.5.4 工具统一注册（9-2）
| 工具 | 类型 | 实现 | 阶段 |
|---|---|---|---|
| knowledge_search(query, kb_ids?, top_k?) | 内置，只读 | §3.4.3 全链 | 2 |
| list_knowledge_bases() | 内置，只读 | 当前租户的库列表（RLS） | 2 |
| ask_user(question) | 内置，无副作用 | 结束本轮并反问 | 2 |
| table_query(question, table_name?) | 内置，只读 | Text2SQL 三道护栏，查 `schema_registry` 登记的业务库表 | 3 |
| image_lookup(query, kb_ids?) | 内置，只读 | 视觉向量+caption 检索，回链 | 3 |
| MCP 工具 | 外部，按其声明 | `core/mcp/` | 读：按 ACL；**写：需审批** |

- **注册**：`core/mcp/tool_registry` 是唯一注册点，向 LangGraph 暴露 `StructuredTool`；图节点不认识具体工具；
- **权限矩阵** `tools.acl`：工具 → 允许角色；无权限的工具不出现在模型的工具列表里；
- **读写判定**：工具声明 `side_effect: bool`；MCP 工具按 annotations 与名称启发式判定，拿不准按写处理；
- **落库**：每次调用写一行 `tool_calls`（参数脱敏），审批被拒记 `skipped` 并在 `error_msg` 写明原因（不改枚举）。

### 3.5.5 人在回路（9-3，红线 27）
- 写类工具调用前 `approve_node` 调 `interrupt()`，图挂起，状态进 checkpoint，`turns.status = waiting_user`；发 `interrupt` 事件（含 `expires_at`）；
- **批准必须由人发起**：`POST /api/v1/chat/{turn_id}/approve`，带 JWT 与 RBAC 校验，动作写 `audit_logs`；**模型不得自审**，图里不存在模型调用 approve 的路径；
- 批准 → `Command(resume="approve")` 恢复 `approve_node`，由它执行工具（同一套节点超时）后回 `agent_node`，返回新的 SSE 流；拒绝 → 该步记 skipped、`error_msg` 写明原因，拒绝原因作为观测交回 `agent_node`；超时（`agent.hitl.timeout_seconds`，默认 300）按拒绝处理：`core/services/approval_timeout` 定时（`agent.hitl.scan_interval_seconds`，默认 60）跨租户扫描 `waiting_user` 轮次，等待起点取挂起那一步 `tool_calls.started_at`；到期的先翻 `running`（§3.6）、写 `audit_logs(deny, reason=timeout)`，再 `Command(resume="timeout")` 恢复，该步记 `skipped`、`error_msg` 写「等待批准超时」；晚到的批准在 `begin_approval` 按 40902 拒绝；
- 挂起期间同会话的新提问不阻塞，另起一轮；进程重启后靠 checkpoint 恢复，仍可审批。

### 3.5.6 Checkpoint（9-4，红线 25）
- `AsyncPostgresSaver`，独立 schema，复用业务库的池配置；
- **线程 id = `{tenant_id}:{session_id}:{turn_id}`**：带租户前缀、按 turn 隔离；
- 读写只经 M08 的 chat 服务，API 层和节点不直接接触 saver；
- **删除**：撤销 turn、删除会话时级联清 checkpoint（无外键，服务层负责）；后台清理已结束轮次超过 `agent.checkpoint_retention_days` 的 checkpoint；
- checkpoint 只用于**中断恢复与轮内重放**。

### 3.5.7 流式（9-5）
图以 `stream_mode=["updates","custom","messages"]` 运行：节点内用自定义事件发 `step / tool_call / tool_result / interrupt / sub_query / citation / table_result / degraded`；`messages` 只取**作答步**的增量进 `token`；事件翻译层（M08）映射到 §3.2 事件名；落库在 `memory_node` 后、`asyncio.shield` 保护下进行，客户端断开也存。

### 3.5.8 MCP（9-6）
stdio/sse-streamable-http 双传输；启动时 `list_tools` 拉取并登记到注册表；空闲超时重连，断连标失效（工具从列表移除，恢复后自动回来）；超时/异常→受控异常作为观测返回模型，记 trace；熔断打开时工具不出现在列表里。

### 3.5.9 提示词版本化（9-7，红线 29）
- `core/agent/prompts/` 一文件一提示词，front-matter 带 `version` 与变更说明；工具描述与 system 提示一并版本化；
- `turns.prompt_ver` 记录当轮版本，`/api/v1/trace` 可查；
- 修改提示词必须跑 golden_set，工具选择/覆盖度不降才合入。

## 3.6 状态机
**文档入库（4-2）**
```
uploading → parsing → indexing → indexed
   │          │            └──────┴─→ partial（failed_items 子项级重放→indexed）
   └──────────→ failed（retry 整篇重放）
删除（唯一删除通道，不软删）：
   api(admin/member) → 处理中(uploading/parsing/indexing) 拒绝 40901 带 status
   → 整行快照入 recycle（保留 recycle_days）→ 清派生数据（先派生后源，失败记 failures 不阻塞）
   → 硬删本行；到期快照由 reconcile 清除
```
**Agent 轮次（turns.status，待增列）**：`running → completed(final) | completed(forced) | failed | cancelled`；`running → waiting_user → running`（中断/恢复，超时回 running 并记拒绝）。
重放同一 turn 以 `UNIQUE(session_id, seq)` 幂等；撤销清整轮与 checkpoint，trace 保留。

**工具调用**：`running → ok | failed | skipped`（被拒绝/被熔断跳过记 skipped）。
**子状态**：caption/ocr/table `ok | failed | degraded`，子项失败不影响主体可检索。
**熔断器**：`closed →（连续失败达阈值）open →（reset_timeout）half-open → 探活成功 closed / 失败回 open`。
**GPU 模型**：`unloaded → loading → loaded →（OOM/空闲超时）unloaded`。

---

# 附录

## A. 非功能、部署与运维要点
**性能（7-2）**：单机档 Uvicorn 1 worker + worker×1；连接池 `pool_size/max_overflow` 按容量配置；入库/caption/embedding/reconcile 走队列削峰；语义缓存/权限令牌走 Redis；GPU 信号量=1 串行；LLM 并发闸限流；决策用 light、作答才用 strong；首个事件先发 `step`。

**可恢复性（单机档，替代 HA）**：PG/Chroma persist/storage 三处持久化卷+每日快照（backup.sh）；`docker compose up -d`（restart: unless-stopped）+ 启动 reconcile + 中间状态重入队，RTO≤10min；挂起中的轮次靠 checkpoint 恢复；容器 healthcheck+mem_limit。**集群档（7-3）**：多副本+LB+降级链+主从+熔断退避。

**备份一致性顺序（7-4）**：「① 暂停 enqueue（维护模式）→ ② PG pg_dump（含 checkpoint schema）→ ③ Chroma persist 目录快照 → ④ 对象存储增量 → ⑤ 恢复 enqueue」；恢复按逆序+启动 reconcile 校验三处一致。

**安全（8-1/8-2）**：租户隔离五面（API/服务/存储/缓存/向量库 + checkpoint 线程前缀），PG RLS fail closed；JWT（含 refresh）+RBAC+bcrypt；**`JWT_SECRET` 只来自环境变量，空或占位值一律拒绝启动，不分档**；参数化查询；回链 302 签名 URL；审计日志；工具参数落库前脱敏；写类工具必审；限流 tenant+user 双维度。

**可观测（8-3/8-4）**：`trace_id` 贯穿一轮，span 记 name/kind/status/token/degraded/ms；kind 含 agent.step/tool/retrieve/vision/table/text2sql/query_transform/degrade（SQL 与工具参数脱敏）；标准 **OpenTelemetry** exporter，后端用可自托管的开源方案（OTel 直接接入），**不绑定商业厂商**；**trace 保留期默认 30 天**；看板：降级率/循环触顶率/工具调用成功率/回答内降级条/GPU 状态。

**环境变量与配置优先级**：`env > configs/{profile}.yaml > base.yaml > 代码默认`。关键 env：`CONFIG_PROFILE`（single_laptop/dev/prod）、`DATABASE_URL`、`REDIS_URL`、`JWT_SECRET`、`MODELS_YAML`、各模型的 `*_API_KEY`、`HF_HOME`。配置中心仅在集群档可选接入。
- **settings 不读取 `.env`**；本机直接跑 `pytest`/`uvicorn` 要先导出环境变量；容器环境的 `.env` 由 compose `env_file` 注入；
- `JWT_SECRET` 校验在 `get_settings()` 首次调用时执行，有缓存；`tests/conftest.py` 给测试进程固定密钥。

**Windows/WSL2 单机注意**：
1. 数据卷放 WSL2 ext4（Docker named volume 或 `\\wsl$\...`），**严禁挂 `/mnt/c/...`**（9P I/O 慢 10 倍以上）；
2. `HF_HOME` 设独立 volume；
3. compose 显式 `gpus: all` + `deploy.resources.limits.memory`；无 GPU 自动降级 CPU 慢速档；
4. 服务场景禁「合盖睡眠」；休眠冻结由启动 reconcile + 快照兜底；
5. NVMe 预留 ≥ 100GB（模型缓存 ~10GB + 向量库 + PG + storage）。

**容量规划**：单机档 5~20 QPS、5 并发入库、10 万 chunk；集群档 200 QPS/50 并发；PG 表格行/trace/checkpoint 按 tenant 分区可演进。

**分阶段点亮（10-2）**：
- **阶段 1 文本 RAG 基础**：文本向量+FTS+RRF+rerank+condense+trace+级联删+降级开关；
- **阶段 2 Agent 运行时**：LangGraph 骨架、三个内置工具、模型分级、checkpointer、HITL、SSE 新事件、LLM 并发闸、提示词版本化、反馈接口、schema 迁移；
- **阶段 3 多模态与精确问答**：caption+视觉向量+多模态回答+Text2SQL（`table_query`/`image_lookup`）+MCP 工具接入；
- **阶段 4 评测与记忆**：golden_set 全量评测+轨迹评测+长期记忆+看板+OTel；
- **预留 5 集群化**：换 Milvus 承载多向量、多 Agent 子图、GraphRAG 另立项。

**测试评测（10-1）**：UT（chunker/RRF/SQLGuard/image_filter/condense/路由/确定性 id/gpu_manager 状态机/租户上下文/架构守卫/循环边界/工具权限）；集成（testcontainers：三写幂等重跑、级联删清空、partial 子项重放、Text2SQL 端到端、多路降级、孤儿回收、GPU OOM 自愈、RLS 跨租户拦截、HITL 中断恢复、checkpoint 清理）；E2E（上传→入库→问答：无工具轮/工具轮/反问/审批）。**golden_set.jsonl 判分**：工具选择准确率、Recall@K、精确路行级一致、LLM-as-judge 覆盖度、轨迹（步数、工具调用正确率）；护栏负例 100% 拦截/降级/标 partial，**未达阈值不放行**；`turns.feedback` 的差评回流评测集。

## B. 特性 → 章节 → 模块反查索引
| 特性 | 依据章节 | 落位模块 |
|---|---|---|
| 1-1 混合检索 RRF / 1-2、1-3 三路并行 / 1-4 重排 / 1-5 路由 / 1-6 condense / 1-7 sub_query / 1-8 Text2SQL / 1-9 父块扩展与提示词组装 / 1-10 检索纠错 | §3.4.3 | M03 retriever/reranker/question_transform/prompt_assembler + M02 |
| 2-1~2-3 图片四表示 / 2-4、2-5 表格双写 | §3.4.1 | M03 vision/tables + M02 + storage |
| 3-1~3-4 chunk 策略 | §3.4.2 | M03 chunking/vectorstore + M01/M02 |
| 4-1 三写幂等 / 4-2 状态机 / 4-3 级联删 / 4-4 更新 / 4-5 子项重放 / 4-6 caption 失败处理 | §3.4.4/§3.6 | M02 + M03 consistency + M08 |
| 5-1 配置降级 / 5-2 运行时降级 / 5-3 BudgetGuard / 5-4 CircuitBreaker / 5-5 ContextBudget / 5-6 SemanticCache / 5-7 fallback_chain / 5-8 原文片段兜底 | §3.4.5 | M01 + M13 + M04 |
| 6-1 turn 基本单位 / 6-2 上下文策略 / 6-3 分叉归档 / 6-4 会话文件 / 6-5 长期记忆 | §3.4.6/§3.3 | M02 + M08 + core/memory |
| 7-1 三红线 / 7-2 性能 / 7-3 集群 / 7-4 备份恢复 / 7-5 部署形态 | §2.1/附录 A | M09/M12/M02/queue |
| 8-1 租户隔离 / 8-2 认证授权 / 8-3 trace 贯穿 / 8-4 保留期与看板 | §3.3/§3.2/附录 A | M01/M02 RLS/M07/M09/M11 |
| 9-1 有界循环 / 9-2 工具注册 / 9-3 HITL / 9-4 checkpoint / 9-5 流式 / 9-6 MCP / 9-7 提示词版本 / 9-8 模型分级 / 9-9 Agent 定位 | §3.5/§2.5/§2.6/§1.1 | M05 agent + M06 mcp + M13 + M01/M04 |
| 10-1 测试评测与反馈 / 10-2 分阶段点亮 | 附录 A/§3.2 | M14 + M01/M12 |
| GPU 资源管理 | §3.4.7 | M03 gpu_manager + configs |
| 模型工厂 | §2.5 | M01 models.yaml + M04 factory.py |

## C. 关键设计决策与红线（29 条）
1. ColQwen/ColPali 多向量已砍；视觉召回用「全局单向量+caption+rerank」兜，未来换 Milvus。
2. Text2SQL 必过三道护栏（只读/白名单按 tenant+部门隔离/强制 LIMIT+超时），schema linking 先行、结果带单位。
3. 图片三处分离（对象存储/PG/Chroma），禁止原图塞 PG 或 Chroma。
4. 占位符必须按 text_offset 按位回插。
5. 图片必须过滤（pHash+尺寸+去装饰）防向量库污染。
6. 表格双写+行组带表头单位；大表靠 SQL 聚合不塞全表。
7. 评测先行：golden_set 决定开关与阈值，护栏负例 100% 拦截，提示词改动不过评测不合入。
8. 多租户贯穿五面，PG RLS 兜底 fail closed。
9. Agent 与 RAG/工具边界：core/rag 只检索、core/mcp 只工具，Agent 节点只编排。
10. chunk 结构化感知+parent-child；换 embedding=新 collection 全量重建。
11. 三写一致性：确定性 id+upsert 幂等+状态机+孤儿回收；顺序对象存储→PG→Chroma；全文索引由 `chunks.tsv` 生成列派生。
12. 删除/更新级联：删除走 recycle 快照通道，不软删；更新=重建；同库同 content_hash 未 force 拒绝。
13. VLM caption 失败按失败处理：标记+隔离+可重放，不悄悄塞空描述。
14. 优雅降级：gather(return_exceptions) 一路挂不整体报错，仅全路失败才硬报错。
15. condense、sub_query、classify_route、grade 任一失败均回退上一层结果（原 query / 不拆 / 规则 / 不纠错）。
16. 架构三红线：无状态/异步优先/全链路幂等。
17. 检索基本盘=向量+关键词常驻，其余按开关叠加。
18. 降级配置驱动：settings 唯一事实源，未配即降级，运行时不探测。
19. 会话轮次为上下文基本单位：按轮切窗/摘要/撤销/幂等，杜绝按条数拦腰截断；跨轮历史从 turns 重建。
20. 会话文件三处分离+两种语义，随会话级联，reconcile 兜底。
21. **部署形态只活在配置里：单机档与集群档零代码差异。**
22. **单机 GPU 信号量=1 串行 + 模型懒加载，OOM 自动降级；本地 VLM 与常驻 embedding 模型互斥加载。**
23. **业务代码 import 不到任何 provider 具体类（含 LangChain 厂商模型类）；`if provider == "..."` 只允许出现在 factory 目录内。换模型 = 只改 models.yaml + 重启，业务代码零 diff。**
24. **向量检索不带 tenant_id 过滤，租户边界靠 kb_id：传入检索的 kb_ids 必须先在 RLS 会话中校验归属；没有租户上下文不得开无租户会话读库。**
25. **★checkpoint 表不受 RLS 保护：线程 id 必须带 tenant 前缀，读写只经服务层，删 turn/会话时级联清除。**
26. **★Agent 循环有界：步数/节点超时/墙钟/预算四道边界至少一道生效，触顶强制收尾而非报错。**
27. **★有副作用的工具调用必须经人批准；只读免审；模型不得自审；Text2SQL 永远只读；审批动作写 audit_logs。**
28. **★任何框架封装不得绕过 trace、降级矩阵、工厂三道。**
29. **★提示词带版本号，turn 记录版本，改动必须过评测门。**

## D. 决策记录（ADR，v5.0）
| # | 决策 | 结论 | 理由 |
|---|---|---|---|
| D1 | 图形态 | 全走 Agent，模型自主决定是否搜库/调工具/反问，循环有界 | 系统本质是 Agent；固定管线每问必检索、无法处理多步任务 |
| D2 | 检索纠错 | 做，默认关 | 多一次模型调用，评测证明收益再开 |
| D3 | agent_tasks 表 | 标废弃，第 2 步迁移删除 | 有界循环以 turn 为单位，多轮对话靠 turns 历史即可；删除是破坏性迁移，单独一步做 |
| D4 | HITL 范围 | 按行业标准：写类必审、只读免审、模型不自审 | 工具审批的行业通行做法 |
| D5 | 模型分级 | light/strong 两角色，各自 fallback | 决策与作答的推理需求不同；当前同为 glm-4-flash |
| D6 | 工具层 | 内置 + MCP 统一注册 | 图只认识一种工具形态，扩展只改注册表 |
| D7 | 长期记忆 | 自建表，受 RLS，阶段 4 实现 | LangGraph BaseStore 无 RLS |
| D8 | 高层封装 | 不绝对禁用，但不得绕过 | 红线 28 |
| D9 | checkpointer 隔离 | tenant 前缀线程 id | 红线 25 |
| D10 | SSE | 新增 step/tool_call/tool_result/interrupt | Agent 过程可见 |
| D11 | 观测 | OTel 标准 + 开源自托管后端 | 免费、不绑厂商 |
| D12 | 文档对齐代码 | 表名/枚举/结构以代码为准 | 事实源唯一 |
| D13 | 提示词版本化 | 做 | 红线 29 |
| D14 | 反馈 | turns.feedback + 接口 | 评测集来源 |
| D15 | 并发 | LLM 并发闸、节点超时、单机 1 worker | 防止并发打满外部 API 与 VRAM |
| D16 | 文档形态 | 保持单文件 | 维护者单人，拆分增加跨文件漂移 |
| D17 | route 枚举 | 沿用 `TurnRoute`（rag/structured/agent/chitchat/clarify），由实际发生的工具决定，不新增枚举 | 代码已有，零迁移 |
| D18 | 被拒的调用 | `tool_calls.status = skipped` + `error_msg` 写原因 | 不改 `ToolCallStatus` 枚举 |
| — | 不采纳 | BaseStore 存记忆；`langchain` 元包与 prebuilt agent 作默认；`langchain-mcp-adapters`；无上限 ReAct；多 Agent supervisor（留阶段 5） | — |

## E. 事实源对照表
| 事实 | 唯一归属 |
|---|---|
| 表列、约束、枚举（含 DocStatus/TurnRoute/ToolCallStatus） | `core/db/models.py` + `core/db/migrations/` |
| 配置默认值、降级开关、检索参数、agent 参数 | `core/config/settings.py` + `configs/*.yaml` |
| 模型能力与分级 | `configs/models.yaml` |
| 依赖与版本 | `pyproject.toml` + 锁文件 |
| 提示词及其版本 | `core/agent/prompts/` |
| 错误码 | `core/config/constants.py::ErrorCode`（HTTP 状态映射在 `app/api/errors.py`） |
| SSE 事件名 | `core/config/constants.py::SSEEvent` |
| 部署编排、备份脚本 | `deploy/` |
| 目录结构、模块进度 | 仓库本身（文档不记进度） |
| 不变量、流程、红线、决策 | **本文档** |

## F. 代码对齐清单（按步骤，属计划不是现状）
| 步 | 代码改动 | 对应章节 |
|---|---|---|
| 1 | `pyproject` 加 `langchain-openai`（只设下界）；`models.yaml` 的 `llm` 拆 `light/strong`；factory 增 `get_llm(role)` / `get_chat_model(role)`；`settings` 增 `agent` 段、`retrieval.enable_grader`（默认关）、`tools.acl` | §2.2、§2.5、§3.5.3 |
| 1 | 清理 `constants.py`：`TurnStatus` 补 `WAITING_USER`（全仓库无引用；第 2 步作为 `turns.status` 列的枚举迁入 models）；`Route` 全仓库无引用，改名 `RetrievalRoute`，只留检索层的 semantic/precise/hybrid；开头那个空的 `ErrorCode` 占位类与文件末尾的正式定义重复，删占位 | §3.3 |
| 2 | 迁移：`turns` 增 `status/prompt_ver/feedback/stop_reason`；删 `agent_tasks` 表与 `turns.agent_task_id`；建 `memories`；`tool_calls` 加 `UNIQUE(turn_id, seq)` | §3.3、D3 |
| 3 | `core/agent/` 状态图与节点；`core/mcp/tool_registry`；`services/chat.py` 的 `_search_query` 下沉到 `knowledge_search`，`run_turn` 改为跑图 + 事件翻译；`SSEEvent` 增四个事件 | §3.5 |
| 4 | LLM 并发闸；`/approve`、`/feedback` 接口；OTel exporter；`audit_logs` 记审批；维护模式接口 | §3.5.5、§3.2、附录 A |
