# idf 全文路（FTS idf 排序）落地方案

状态：v1.0 结案（2026-12-30）。§9.1–9.8 全部已定并落地：V1 `81c57b7`、A 片 `2baa1ba` + `f531b25`、B 片 `afd8b3f`、默认值翻 true `8ba1285`、9.6 `60644c4`、9.7 `dcb90ee`、9.8 `99ab15c`、§7 ② 不做 `f91a918`。决策项见 §9；证据索引见附录 A；排序类原文见附录 B；遗留见 §11（11.1 枢纽簇另立方案，11.4 成本待正式测）。
证据口径：eval/tmp 探针 AQ–BC（无 rerank、路宽 20、120 条：hard/easy × kw/sem 各 30；同进程同命中的 A/B）。

## 0. 一句话
把评测里验证过的 idf 排序 FTS 路（PlanBFtsSearch）以配置开关落进生产检索链，灰度替换默认的 ts_rank_cd 路，用正式评测闸门验收。

## 1. 背景与证据
现状：hybrid = 向量（Chroma）+ FTS（PG tsvector/tsquery，ts_rank_cd）→ rrf_fuse（k=60，并列按 chunk id）→ top_k。

| 路（MRR） | hard kw | hard sem | easy kw | easy sem |
|---|---|---|---|---|
| 向量单路 | 0.9222 | 0.8833 | 0.8056 | 1.0 |
| 现状 ts_rank_cd + 融合（生产基线） | 0.6892 | 0.2570 | 0.8167 | 0.9667 |
| idf 直调（上限） | 1.0 | 0.9667 | 0.9667 | 1.0 |
| idf + 融合 V0 | 1.0 | 0.95 | 0.8833 | 1.0 |
| idf + 融合 V1（§9.1） | 1.0 | 0.9667 | 0.9667 | 1.0 |

- R-2：idf 路把 gold 排 FTS 第 1 名 **120/120**，相对向量单路 +7.8 / +6.7 / +7.8 / 0。
- 现状路的伤害三层（H14）：ts_rank_cd 在 hard 集把 gold 排出 FTS top-20 **19/60**（kw 11、sem 8）；等权 RRF 让 FTS-only 块拿整票（1/61）与向量第 1 的 gold 并列；k=60 放大长路垃圾（H17）。
- 融合层在好路上吃掉 1.7 / 8.3：10 条镜像并列（gold 与兄弟各一票同分）由 uuid 裁决（H15）。
- 好路上路长零效应：fts_top_k=5 与 20 等效（AX）；坏路上截短非单调且无防护（H16 改写）。

## 2. 目标 / 非目标
目标：生产链可用配置切到 idf 路；正式评测 R@k / R(doc) / MRR / degraded 过闸门（min_recall 0.85，min_n 60）；两路可回退。
非目标：不改切块策略、不换嵌入模型、不动 reranker（本方案全部口径无 rerank）、不在此方案内修枢纽簇（§11）。

## 3. 方案
3.1 配置开关（§9.2 已定）：`retrieval.fts_ranker = "ts_rank_cd" | "idf"`，默认 ts_rank_cd；全局键、进程级切换（评测进程设 `CONFIG_ENV_RETRIEVAL__FTS_RANKER=idf`），每租户覆盖不在本期。
3.2 检索链变化点：仅 FTS 路实现类；`HybridRetriever` 对 FTS 结果的消费、`rrf_fuse`、top_k 不变。
3.3 池与截取：FTS 侧取 `k*5` 池（沿用 planb_retr 口径），重排后截 fts_top_k（默认 20；好路上 5 等效，参数保留）。
3.4 排序函数：沿用附录 B 实现（分词 + idf 加权，jieba 分词在池上做，成本见 AN）。本方案不重定义公式。
3.5 df 统计来源：见 §5（§9.4 已定）。

## 4. 实现位置：Python 侧 vs SQL 侧
| | Python 侧（移植 PlanBFtsSearch） | SQL 侧（自定义函数/表达式） |
|---|---|---|
| 与验证口径一致性 | 高（同一份代码） | 需重验证 |
| 成本 | 池 k*5 上分词 + 打分，AN 已测 | 一次 SQL，需 df 入库 |
| 风险 | jieba 冷启动、df 需预计算 | PG 函数部署、迁移 |
建议：先 Python 侧落地（与评测同代码），SQL 侧作为后续优化，不在本期。

## 5. df 统计来源（§9.4 已定）
- a′) 每租户 ts_stat(tsv) 物化到 fts_df_stats；入库 / 删除只标 stale，idf 路读到 stale 先用旧统计、后台刷新（stale-while-revalidate）；刷新失败回退池序 + degraded（已定，见下）。
b) 查询时在池内统计（快但有偏：取决于池与 k，单词查询退化；仅作探针口径，不作生产方案）。
c) 维护 df 表（需与写入链路同步：与 sync_chunks 重试交织、热点词行竞争、会漂移；不采用）。

## 6. 边界回退与日志（§9.3 已定）
前提修正：`PlanBFtsSearch.search` 只返回 `[]`（池空）或排好序的列表；「gold 不在池内返回 None」是探针名次函数的未命中标记，不经 `_road`。生产须定死的是三种边界：
- 池空：返回 `[]`，9.7 的 `fts_empty` 日志覆盖；
- 池非空但查询词无 df / df 统计缺失：显式回退池序（= ts_rank_cd 的 top-k），并记 `degraded`（`fts_idf_unavailable` / `fts_idf_failed`）。
配套：`_road` 对 None 路记日志——已由 9.7 + 现有 degraded warning 闭合；§7 `route_accuracy` 排除带 `fts_idf_*` 的样本。

## 7. 可观测性配套（与落地同批）
- `route_accuracy` 口径修正（idf 路排除带 `fts_idf_*` 降级的样本）；
- `hits.score` 不再被 RRF 分覆盖（fusion.py L39），保留原始分到 hits 字段；——**已定：不做（2026-12-30，§7 ② 关闭）**：`score` 在 `rrf_fuse`（L39）改为 RRF 分、再经 `apply_rerank` 改为 reranker 分，生产默认下模型与报告看到的都是 reranker 分；两路原分（相似度 / ts_rank_cd 或 idf 分）不可比，不能放回 `score`；指标只按名次。需要路级诊断时另立：`SearchHit` 加 `road` / `raw_score`（协议不动）。
- `_road` 对 None 路记日志——已闭合（9.7 `fts_empty` + degraded warning）。
均在 eval/日志层，不碰检索逻辑。

## 8. 灰度与验收
1) 开关默认 off 落代码。——**已落，commit `afd8b3f`**（B 片：`retrieval.fts_idf: bool = False`；键名偏差见 9.2）。
2) 评测租户 on，跑 `python -m app.core.eval.score --tenant t-eval --k 5` 过 gate.py。——**已跑（2026-12-30）**：评测进程级 env `CONFIG_ENV_RETRIEVAL__FTS_IDF=true`；五次 = hard × {off, on} × rerank {开, 关}（rerank 关用 `CONFIG_ENV_RETRIEVAL__ENABLE_RERANK=false`）+ easy × on（rerank 开）。on 的两次 gate 均 PASS（min_recall 0.85）；报告 `eval/tmp/c_slice/<name>/`（不入库）。
3) 四数对比（hard：60 条 = 30 个独立实体 × kw/sem 两问法，见 11.2）：
   - rerank 开 · off：R@5 100% / R(doc) 100% / MRR 0.992（kw 0.983、sem 1.000）/ degraded 0.0% / PASS
   - rerank 开 · on ：R@5 100% / R(doc) 100% / MRR 0.992（kw 0.983、sem 1.000）/ degraded 0.0% / PASS
   - rerank 关 · off：R@5 68.3% / R(doc) 75.0% / MRR 0.436（kw 0.661、sem 0.212）/ degraded 0.0% / **FAIL**
   - rerank 关 · on ：R@5 100% / R(doc) 100% / MRR 0.992（kw 1.000、sem 0.983）/ degraded 0.0% / PASS
   - easy · on（rerank 开）：R@5 100% / R(doc) 100% / MRR 0.992（kw 0.983、sem 1.000）/ degraded 0.0% / PASS；与 12-29 的 off 基线逐项相同。
   - 逐条：rerank 开时 off/on top-1 60/60 相同、57/60 命中顺序全同（3 条仅第 5 位不同）；rerank 关时 40 条由非第 1 修复为第 1（off 非第 1 共 41：kw 11 / sem 30，其中 19 条 recall 0）。
   - 残差归属：reranker 对只差编号数字的标题不区分（`kw-h0002`：0.9980 vs 0.9978；easy `kw-0013`：0.9991 vs 0.9991），idf 路对同主题多版本不区分（`sem-h0016`：2022 / 2025 / 2024 三版 0.0325 / 0.0323 / 0.0318）；两者残差不重叠。9.x 候选（另立，不动）：reranker 近平局时以 idf 路序作并列键。
4) 预期修订：原文「hard 两组显著上升、easy 不降」只对 **rerank 关**成立；rerank 开时为**非劣**（逐项相同，差 0 < 0.005）。验收口径（A）：rerank 开非劣 / rerank 关显著上升 / easy 不降 / degraded 不升——四条全过。成本（单次，§11.4 待正式测）：on 比 off +7.0 s（rerank 开，含一次同步 `ts_stat`）/ +5.0 s（rerank 关），约 +0.1 s/查询。
5) 翻默认值：**已落，commit `8ba1285`**（2026-12-30）：`settings.py` 默认 `True` + `base.yaml` `true`，关用 env `CONFIG_ENV_RETRIEVAL__FTS_IDF=false`；全量 pytest 525 passed；sanity（默认链路、无 env、`eval/golden_hard.jsonl` 60 条）与 `on_hard` 逐条同序同分（300 hit：顺序差 0、分数差 0），四数不变（R@5 100% / R(doc) 100% / MRR 0.992 / degraded 0.0%）。上线后按租户预热 `python -m app.core.rag.df_stats <tenant_id>`（只补缺行），对冲首查询同步 `ts_stat`（`t-eval` 675 子块实测无感：`fts_df_stats.built_at` 2026-12-30 06:29:47Z）。
验收阈值：沿用闸门 min_recall 0.85；另记 degraded 变化。
跨运行对比规矩：差 <0.005 MRR 视为噪声（复现性 §11.3）。

## 9. 决策项（全部已定并落地，记录按时间序追加）
9.1 V1 并列键（fusion.py L36）：`(c,)` → `(FTS 名次, 向量名次, c)`。好路 +0/+1.7/+8.3/0，错路 ≤0.017（现实）/ ≤0.035（最坏）。依赖 FTS 路可信，建议与 idf 路同批。——**已定：要，已落 `81c57b7`**（见下）。
   落地记录（2026-12-29）：**已落，commit `81c57b7`**（3 files，+15/−3；单测 21 passed；验收 8/8 PASS）。
   - 与本行原文的差异：并列键落地为 `(score 降序, FTS 名次, id)`，**未采用「向量名次」第二键**——生产 `rrf_fuse` 复现 AV 16 数逐位相同，说明本语料上镜像并列由 FTS 名次单独即可裁决，向量名次不增信息却要多算一张表。`fts_index: int | None = None`（默认 None = V0，现有调用方不变）；`fts_rank` 以条件表达式构造，None / 越界 / 负数均退回 `{}`；不在 FTS 路的块排所有有名次块之后（哨兵 `1 << 30`），末键仍为 id 保证确定性。
   - `hybrid.py` 唯一调用点 `fts_index=len(roads) - 1`（FTS 任务恒在末位；单路无并列对象，V1 无效）。测试 +1（默认 V0 不变 / 信 FTS 路 / 信向量路 / 越界退回 / 负数退回）。
   - 验收（同进程命中，kw / sem，V0 → V1）：PlanB 路 hard 1.0000/0.9500 → **1.0000/0.9667**、easy 0.8833/1.0000 → **0.9667/1.0000**（与 §1 表 V1 行一致）；现状路 hard 0.6892/0.2570 → 0.6890/0.2403、easy 0.8167/0.9667 → 0.8833/0.9667（中性）。
   - 结论：对 PlanB 路正收益、对现状路中性。原文「与 idf 路同批」改为**先行落地、作为 PlanB 前置**（无 V1 则 idf 路好路上的 1.7/8.3 仍由 uuid 裁决吃掉）。`rrf_k` 未动；数据层根治见 §11.1。
9.2 配置键名与作用域（全局 / 每租户）。——**已定：全局键（A），随 idf 路一并落**；键名实落 **`retrieval.fts_idf: bool`**（与下文 `fts_ranker` 的偏差见落地记录）。
   决策记录（2026-12-29）：**已落，commit `afd8b3f`**（B 片；A 片 `2baa1ba` + `f531b25`）。与原文的偏差（2026-12-30 已定：改文档对齐代码）：① 键名 `fts_ranker: Literal["ts_rank_cd", "idf"]` → **`fts_idf: bool = False`**（开关即方案：`True` = idf 路，`False` = 原 `ts_rank_cd` 路；`configs/base.yaml` 的 `retrieval:` 段显式写出，惯例不变）；② env 键 `CONFIG_ENV_RETRIEVAL__FTS_IDF=true`（`__` 分层；bool 由 yaml 解析，原文「自动小写」不属实）；③ 消费点是 `rag/assembly.build_fts(cfg, session_scope)`（原文 `build_retriever`）——`PGFtsSearch.__init__` 在构造期写死 `ORDER BY ts_rank_cd` 这一点属实，故 idf 路为独立类 `IdfFtsSearch`，开关在装配期决定；④ `fts_idf=True` 而 `fts_segmenter != "jieba"` 时无效（构造期回落 `PGFtsSearch`）；⑤ 测试实落：默认 `False` / `Settings(retrieval={"fts_idf": True})` 生效（无 Literal，故无「拒绝非法值」一项）。下文三条保留原文，按本条理解。
   - 键名：`settings.py` `RetrievalConfig` 加 `fts_ranker: Literal["ts_rank_cd", "idf"] = "ts_rank_cd"`（先例 `fts_segmenter`；默认即 §8 第 1 步「默认 off 落代码」）；`base.yaml` `retrieval:` 段同步加 `fts_ranker: ts_rank_cd`（该段全量显式，保持惯例）。——**实落 `fts_idf: bool`，见决策记录。**
   - 作用域（A，全局）：覆盖链 `CONFIG_ENV_* > {profile}.yaml > base.yaml > 代码默认` 无租户级，`get_settings()` 为进程级单例。§8 第 2 步「评测租户 on」= 评测进程起时设 `CONFIG_ENV_RETRIEVAL__FTS_IDF=true`（实落键名；原文 `FTS_RANKER=idf`；`__` 分层），API 进程不受影响。每租户覆盖不在本期：日后若要同进程混跑，在同一键上追加 `fts_ranker_by_tenant` 映射（来源 yaml/env，改后需重启）；DB 表不采纳（为一期灰度引入迁移 + RLS + 缓存失效，代价不成比例）。
   - 消费点：`assembly.build_retriever(tenant_id)` 按 `get_settings().retrieval.fts_ranker` 选 FTS 路实现类（`PGFtsSearch.__init__` 在构造期把 `ORDER BY ts_rank_cd` 写进 `self._sql`，ranker 是构造期决定）；`HybridRetriever` 不动（§3.2）。idf 路落地前该键无消费者。——**实落消费点：`rag/assembly.build_fts`**；测试实落见决策记录。
9.3 None 回退（§6）。——**已定：池空 `[]`；无 df / df 缺失显式回退池序 + degraded**（见下）。
   决策记录（2026-12-29）：**已落，commit `afd8b3f`**（B 片：池空 `[]` / 无 df → 回退池序 + `fts_idf_unavailable` / 统计缺失 → 回退池序 + `fts_idf_failed`，单测 3 条 + DB 集成）。§8 五次评测 degraded 全 0，未触发回退。配套 §7 `route_accuracy`「排除带 `fts_idf_*` 的样本」一项未落、待定（`route_accuracy` 只比路由标签，与检索结果无关；建议不做）；无 `route_fn` 时的分母修订另见 §7 修订提交。
   - 前提：`PlanBFtsSearch.search` 只返回 `[]` 或列表（附录 B；本地 `eval/tmp/planb_retr.py` L37–L55 逐行一致）；None 是探针名次函数的未命中标记（`idf_dryrun.py` L34，`road_probe.py` L55 计 miss），不经 `_road`。原文「返回 None」据此修正。
   - 三种边界：池空 → `[]`（9.7 日志）；池非空但 `toks` 为空（查询词 df 全 0；df 准确时不应出现，出现即 df 与分词不同步）→ 回退池序 + `degraded` 记 `fts_idf_unavailable: 查询词无 df（df 统计与分词不同步？）`；df 统计缺失（§9.4 依赖）→ 回退池序 + `fts_idf_failed: df 统计缺失`。不采用「无 df 也返回 `[]`」：tsquery 已命中，不为口径纯净丢真实结果。
   - 配套与落地：§7 `route_accuracy` 排除带 `fts_idf_*` 的样本；移植取 `score`（L52–L55 `sb` 为死代码，不移植），排序末键加 `h.id`；测试 +3（无 df 回退且 degraded 含原因 / df 缺失同 / 正常打分不进 degraded）。
9.4 df 来源（§5）。——**已定：a′（ts_stat 物化 + stale-while-revalidate，不入入库事务）**（见下）。
   决策记录（2026-12-30）：**已落，commit `2baa1ba` + `f531b25`**（A 片：`fts_df_stats` 增量迁移 + `rag/df_stats.py` + stale 挂点）；消费在 B 片 `afd8b3f`。实测：`t-eval` 一行 ndoc_total=675、stale=false、built_at 2026-12-30 06:29:47Z（首次 idf 请求同步计算，落在评测进程内，耗时无感）；「以 §8 golden 重测」已完成（§8 第 3 步）。
   - 事实：全仓无 ts_stat、无「建索引后」钩子——入库是单文档异步流水线（终点仅 set_status，删除走 delete_to_recycle）；ts_stat(sqlquery) 返回 (word, ndoc, nentry)，ndoc 即 df，查询串可按 tenant_id 过滤；池是 kb 级，统计取租户级（idf 先验，与 RLS 同键）。
   - 方案：表 fts_df_stats(tenant_id PK, ndoc_total, df jsonb{词位: ndoc}, built_at, stale)；统计源 = tsv 词位（A+B，自带 simple 小写归一化，与 to_tsquery 对齐；标题词计入 df；打分侧已同步数 header_path 对齐（60644c4））；触发点仅标 stale（index() 终点与 delete_to_recycle，置于 sync_chunks 之外，失败只记日志——红线 18）；stale-while-revalidate，无统计时请求内算一次（advisory lock 防重复算），失败 → 9.3 ③ 回退；缺词 df=0 走 Lucene 平滑 ln(1 + (N − df + 0.5)/(df + 0.5))，不触发 ②；迁移纯增量 + `df_stats` 补缺脚本（`refresh` 逐租户、`rebuild` = 只补缺行）。
   - 影响：打分分布改变，附录 C（b 口径）的测量不沿用，落地后以 §8 golden 重测；9.3 ② 退化为守卫，措辞随 §9.5 统一。b 保留为探针口径；c 不采用。
9.5 Python 侧先行（§4）是否同意。——**已定：同意；A→B→C 三片落地，每片带测试**（见下）。
   决策记录（2026-12-30）：**已落**：A 片 `2baa1ba` + `f531b25`、B 片 `afd8b3f`（`IdfFtsSearch` + `build_fts` + 单测 / DB 集成）、C 片 = §8：第 1–4 步 ✓（2026-12-30），第 5 步翻默认值 **已落 `8ba1285`**（2026-12-30）；其间口径小修 `138299e`（§7 ① `route_accuracy` 跳过未路由条目、`rebuild` 补缺措辞、`__main__` 同 loop）、hard golden 入库 `fe8dc84`（`eval/golden_hard.jsonl`）。
   - 事实：FtsSearcher 协议无降级通道，_road 把异常记 fts_failed 并丢弃该路；PGFtsSearch 的池 SQL 可复用；HybridRetriever 构造点不在 lifespan / api/deps / retriever __init__ / services/chat（RAG 直答已退役，检索走 Agent knowledge_search 工具）；删除在 services/documents.py delete_document（快照入回收站 + 外键级联）；fusion.py L39 仍以 RRF 分覆盖原分（§7 ② 已关闭：不做，不归 9.8）。
   - 方案：A 片）表 fts_df_stats + alembic 增量迁移 + rag/df_stats.py（stale-while-revalidate、advisory lock 防重复算、rebuild = 逐租户 refresh 补缺）+ stale 标记挂 index() 终点与 delete_document 事务后，置于 sync_chunks 之外；B 片）retriever/fts_idf.py 的 IdfFtsSearch（池 k·5、附录 B score、Lucene 平滑、②③ 回退池序）+ build_fts(cfg) 开关 + 可选 degraded 参数（构造时 inspect.signature 探测，协议与 _road 不动）+ 单测与 DB 集成；C 片）按 §8 灰度与 gate。
   - 影响：rrf_fuse / rrf_k / reranker / 切块不动；SQL 侧排序仍为非目标；A 片开工前先 alembic heads 定头、grep 定构造点，不按推算写。
9.6 idf 打分是否计入标题词：PlanB 的 score(h) 只数 metadata[content]；索引侧（models.py L151）标题词权重为正文 2.5 倍。已定 ①「计入」（60644c4）：打分侧 c 同时数 header_path 与 content，两处同一 segment()、键对齐、不乘权重；df / 表 / 迁移不动；单测 + DB 用例（真 PG 实证标题词入 df、标题命中不再沉底）；527 passed；sanity 与 tt_flip 逐条同序同分（注意：评测报告不带 header_path，hard 集上标题命中为零变化，收益未在真实语料上验证）。
9.7 _road 对空 FTS 路记 fts_empty 日志（现状：PlanB 池空返回 []，无日志）——**已定：要，已落 `dcb90ee`**（见下）。
   落地记录（2026-12-29）：**已落，commit `dcb90ee`**（2 files，+24/−1；`tests\unit\rag` 128 passed，新测试 3 条逐条 PASSED）。
   - 与本行原文的差异：记在 `hybrid.py` `retrieve()` 内 `gather` 之后，**不在 `_road` 内**（`query` / `kb_ids` / `cfg.fts_top_k` 在此作用域，`_road` 签名不动）；**只记 info、不进 `degraded`**——`degraded` 只记失败/缺能力（红线 18；`test_retriever.py`「正常没有结果 → `degraded == ()`」、`degraded_rate` 口径、工具/API 输出对外可见）。
   - 落点细节：保留 `gather` 原始返回 `results`，`roads` 仍过滤 `None`；`results[-1] == []` 时 `logger.info("fts_empty …")`，放在「两路皆败」的 `raise` 之后。`fts.py` 三处 `return []`（查询侧两处 / 池空一处）暂不细分。
   - 测试 +3：空结果留痕且 `degraded == ()` / 有命中不记 / 失败不是空（`None` ≠ `[]`）。
   - 顺带：`fts.py` L2 docstring 已改为「header_seg(A) + content_seg(B)」（A 片内，`app/core/rag/retriever/fts.py`）；「两路皆败」的 `_failed` 原因已进异常文本、`hybrid` 层无 warning → 新增 9.8。
9.8 两路皆败路径的 warning：`retrieve()` 在 `raise RetrievalUnavailable` 之前不打 `degraded` 日志（原因已在异常文本；`eval/test_runner.py` 断言 `degraded == ()`）。——__已定：要，b 已落 `99ab15c`__（见下）。
  落地记录（2026-12-30）：__已落，commit `99ab15c`__（2 files，+27/−1；全量 529 passed）。
- 事实：_road 只 append 不记日志；retrieve() 的 warning 循环在 raise 之后；生产唯一捕获点 mcp/builtin.py 的 except RetrievalUnavailable 不绑定异常、不记日志（该文件原无 logger）→ 两路皆败零痕迹；评测路径 eval/runner.py 已把原因记进 error 字段，不动。
- 定稿 b：捕获点 `as e` + `logger.warning("知识库检索两路皆败 query=%r kb_id=%s: %s", query, kb_id, e)`（补 import logging + logger）；对模型文案、degraded、异常文本、_road、kb 不可见 / 未装配两支不动。a（raise 前补 warning）不做（评测已有 error 字段，避免一次故障两行日志）；c（异常属性）不做（调用方只用文本）。
- 测试 +2（两路皆败恰好一条 WARNING，含 query / kb_id / 原因且文案不变 / 未装配不记为两路皆败）。本行上文「归 §9.8」改为「另立 §7 ②」，两件事分开。

## 10. 不采纳 / 否决（保留证据）
- rrf_k 60 → 0/10：**不采纳（已定）**。好路零效应；坏路 k=60 在 8 格全部最差、k=0 把逆序 hard sem 0.21→0.59、现实 hard sem 0.26→0.48。理由：语料依赖，向量首位较差语料未测；idf 落地后坏路收窄。H17 结论保留。
- V3 加权 fts=0.7：好路满分、现实路 −0.075、掉出窗口 0.06–0.24，否决。
- 截短 FTS 路：无防护且非单调，否决。

## 11. 遗留
11.1 枢纽簇（H12，语料级）：easy 集向量 top-20 中 76–80% 是同一批近重复块；sem ≥5 次 49 块、kw 35 块、交集 30。头部：8ce22996（20/23 次）、0efd3b8e（13/26）、81db5426（11/27）、02437a39（12/22）、59c72e62（12/23）、32924df7（14/21）、43cf018b（15/16）。镜像并列的「兄弟」几乎全在此簇。成因未查（切块重叠 / 模板化文本 / embedding 各向异性）；hard 集未统计。修它可能从源头消掉镜像并列，属数据层，另立方案。
11.2 评测集结构：easy sem = 10 组 × 3 条改写，有效独立查询 10；闸门 min_n=60 数条目不数独立查询。hard：60 条 = **30 个独立实体 × kw/sem 两问法**（2026-12-30 实测：去重目标块 30，kw/sem 共享），同构。
11.3 复现性：进程内逐位；跨进程嵌入逐位（md5 同）、向量检索在第 k 槽位换入换出（k=5→4–5 位、k=20→20 位），内部名次稳定。
11.4 k*5 池余量；easy 并列真伪；enable_grader；评测 summary 用的 k。成本初测（2026-12-30，单次）：idf on 比 off +7.0 s（rerank 开，含一次同步 ts_stat）/ +5.0 s（rerank 关），60 条；reranker 自身约 0.43 s/查询；待重复 3 次取中位数。
11.5 词频预计算：PlanB 每条查询对 k*5 池的 content 全部分词；优化方向为索引写入时预算词频入 metadata（后续，不在本期）。
11.6 废笔：planb_retr.py 重复导入 ×3 组、.bak、h10_probe.py summary("hard")。

## 附录 A：证据索引
AQ 两集全条目向量×PlanB top-20 → rrf_fuse，非首名逐条；AV 融合变体干跑（V0/V1/V2/V3）；AW 三路压力测试（PlanB / ts_rank / 逆序 × V0/V1/V3）；AX 路长 × 三路 × 两变体；AY 并列面 + rrf_k 0/10/60；AZ–BB 复现性测量；BC 枢纽簇统计。输出文件：eval\tmp\{fs,rl,tf,et1,et2,ef1–ef4}.out。
- C 片（2026-12-30）：`eval/tmp/c_slice/{off_hard, on_hard, off_hard_norerank, on_hard_norerank, on_easy}/golden_20261230T06*.json`（`score.py` 口径，逐条 `items`，hits 键 rank / id / doc_id / score / head）；hard off 基线（12-29）`eval/tmp/reports_hard/`；落地前只读核验探针 FA–TM 与评测探针输出同在 `eval/tmp/`。

## 附录 B：PlanBFtsSearch 原文（抽取自 eval\tmp\planb_retr.py L37–L56）
`python
class PlanBFtsSearch(PGFtsSearch):
    def __init__(self, scope_factory, stat):
        super().__init__(scope_factory); self.stat = stat
    async def search(self, query: str, k: int, kb_ids) -> list:
        kbs = kb_filter(kb_ids)
        pool = await super().search(query, k * 5, kbs)
        if not pool: return []
        N, df = self.stat
        toks = {t for t in segment(query) if t and df[t] > 0}
        idf = {t: math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) for t in toks}
        cnts = {h.id: collections.Counter(segment(h.metadata.get("content") or "")) for h in pool}
        def score(h):
            c = cnts[h.id]
            return sum(idf[t] * c[t] / (c[t] + 1) for t in toks if c[t])
        return sorted(pool, key=lambda h: -score(h))[:k]
        def sb(h):
            cnt = collections.Counter(segment(h.metadata["content"]))
            return sum(idf[t] * cnt[t] / (cnt[t] + K1) for t in idf if cnt[t])
        return sorted(pool, key=lambda h: (-sb(h), h.id))[:k]

`

## 附录 C：stats / 分词 / 打分函数原文（抽取自 eval\tmp\planb_retr.py）
### L29–L36
`python
async def stats(kb_ids):
    async with session_scope(TENANT) as s:
        rows = (await s.execute(text("SELECT c.content_seg FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.kb_id = ANY(:kb)"), {"kb": list(kb_ids)})).scalars().all()
    df = collections.Counter()
    for seg in rows: df.update(set(seg.split()))
    print(f"  stats: 子块 {len(rows)}，词位种类 {len(df)}", flush=True)
    return len(rows), df

` 
