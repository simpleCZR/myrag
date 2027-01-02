# myrag

## 单机部署（deploy/docker-compose.single.yml）

1. 在 deploy/.env 填入 compose 所需的密钥变量（该文件不入库）。
2. 首次启动前先创建数据卷：docker volume create myrag-single_data
   single.yml 以 external 方式引用该卷，它不随 compose down -v 删除。
3. 镜像有变更或新机器首次启动时先构建：docker build --label org.opencontainers.image.revision=<HEAD 短哈希> -t myrag-backend:0.1 backend（Dockerfile 与 .dockerignore 在 backend/，label 用于追溯 Rev）
4. 启动：docker compose -f deploy/docker-compose.single.yml --env-file deploy/.env up -d
   服务只绑定 127.0.0.1:8000，可用 curl http://127.0.0.1:8000/health 检查。

本地向量/重排模型清单见 deploy/models.container.yaml（只读挂载进容器）。

## 安全与启动顺序

- `deploy/.env` 不入库；模板见 `deploy/.env.example`。
- `rag` 仅用于迁移，应用运行使用受 RLS 约束的 `rag_app`；口令由 `deploy/.env` 提供，`deploy/init-dev/10_app_role.sql` 经 `\getenv` 读取，不落值。
- 历史提交中曾含开发口令，已全部轮换失效；不改写 git 历史。
- 启动顺序：先 `docker compose -f deploy/docker-compose.dev.yml --env-file deploy/.env up -d`（pg/redis），再 `docker compose -f deploy/docker-compose.single.yml --env-file deploy/.env up -d`（api）。新机器先 `docker volume create myrag-single_data`。
- 端口只发布到 `127.0.0.1`，勿改 `0.0.0.0`。
- 本地跑 pytest / 直连数据库：`. scripts\test-env.ps1` 读 `deploy\.env` 口令与 compose 模板拼装两条 DSN 注入当前 PowerShell 会话（不写注册表、不打印口令；脚本不含连接串）。
- 配置里的数据库 DSN 不得是占位值（`rag:rag`、`pg-host` 等），进程启动时直接拒绝；凭据只经 `CONFIG_ENV_DATABASE__*` 注入，不进 yaml。

## 变更记录与待办

### 2027-01-02 · 待办 1/2：每请求回查用户、角色以库为准 —— 已交付（提交 a8aa9d5、e303ff9）

- `deps.lookup_principal`：`get_principal` 解析令牌后经库函数 `app_find_user_by_id(tenant_id, id)` 回查 `users`，查不到返回 40101，查到则 `replace(principal, role=user.role)`，之后才 `set_tenant`。令牌里的 `role` 只是签发时的快照。
- 回查不在 `session_scope` 内，也不用绕 RLS 的连接（红线 24）：库函数 `SECURITY DEFINER`、属主 BYPASSRLS，只返回 `id, tenant_id, role` 三列；`auth.find_user_by_id` 用 `get_session_factory()` 的独立只读会话调用，返回冻结的 `UserRole`。
- 补修 e303ff9：`find_user_by_id` 末尾 `return UserRole(...)` 曾缩进到 `if row is None:` 块内成死代码，函数落空返回 None，所有带令牌请求 40101；改缩进后恢复。
- 验证：新增 `tests/db/test_principal_recheck_db.py`（真库：回查 200、改角色后令牌快照被覆盖、删用户 401、刷新链路）与 `tests/unit/test_principal_recheck.py`；`tests/db` 5 passed、`tests/unit` 633 passed。
- 待办 2 随之解决：非 UUID `sub` 在 `get_principal` 即被 40101 拦下，请求到不了审计层。
- 部署：镜像 `myrag-backend:0.1` label `org.opencontainers.image.revision=2ac8346`；`34dd6eb` 的原镜像在重建时因 containerd 存储失引用被删，已从 `34dd6eb` 源码重建等价镜像保留为 `myrag-backend:rollback-20270102-2`，更早的 `rollback-20270102`/`rollback-20270101` 不动；仅重建 api，pg/redis 未重启，约 80s 后 healthy，`/health` 200。

### 2027-01-02 · B‑perm‑1：人工审批（approve）权限收紧 —— 已交付（提交 82c1603）

- 路由 `POST /api/v1/chat/{turn_id}/approve` 增加角色门 `require_roles("admin","member")`：readonly 40301、无令牌 40101。
- 服务层 `begin_approval(..., is_admin)`：非 admin 只能批准自己创建的会话（`ChatSession.user_id`），否则 40401；admin 不受所有权限制。
- `tool_registry.visible()`：用户门与租户门取交集，未配置门时兜底可见。
- 验证：单测/路由/工具注册 623 passed + DB 真实 PostgreSQL 用例 101 passed；线上容器冒烟：readonly→403、member/admin 对不存在轮次→404、零审计写入。
- 部署：镜像 `myrag-backend:0.1`（label `org.opencontainers.image.revision=82c1603`），旧镜像保留为 `myrag-backend:rollback-20270101`；重建流程见上文"单机部署"。

### 2027-01-02 · B‑perm‑1 补测：审批所有权的 DB 用例 —— 已交付（提交 9a1b20a）

- 新增 `backend/tests/db/test_approval_owner_db.py`（160 行）：非 owner 批他人会话 → 40401 且零审计、状态不变；owner 可批自己的会话；admin 可代批他人会话；owner 不存在的孤儿会话 admin 可批。
- `users` 表只有一行真实用户且 `audit_logs.user_id` 有外键，测试在专用租户 `hitl-own-t1` 内用迁移角色插入/删除 `hitl-own-` 前缀的临时第二身份，teardown 清理，不触碰真实用户。
- 验证：`tests/db` 101 passed（无 skip；所有权两条此前因 `users` 仅一行而 skip）。

### 2027-01-02 · B‑perm‑1 补修：审批审计外键 500 → 40101 —— 已交付（提交 34dd6eb）

- `begin_approval`：写入 `audit_logs` 后 `flush()`，捕获 `IntegrityError` 抛 `ChatError(UNAUTHENTICATED)`，由 `session_scope` 回滚；admin 令牌指向已删除/不存在的用户时由 500 变为 40101，轮次状态与审计零变化。
- 不用“回查 `users`”方案：`users` 表有租户 RLS，`session_scope` 内回查会把其他租户的真实 owner 误判为不存在。
- 不改两条现有行为：`user_id=None`（admin，审计 actor 为 None）与非 owner / 不存在 UUID 的 member（40401）。
- 用例：`test_approval_owner_db.py` 新增 `test_admin_with_unknown_user_id_is_rejected`（176 行、5 条）；`tests/db` 102 passed。
- 部署：镜像 `myrag-backend:0.1` label `org.opencontainers.image.revision=34dd6eb`；`82c1603` 的镜像保留为 `myrag-backend:rollback-20270102`，更早的 `rollback-20270101` 不动；仅重建 api，pg/redis 未重启。

### 2027-01-02 · 待办 6：单测状态码断言 + 假会话补 flush

- `parse_sse` 前未断言状态码：`tests/unit/test_chat_routes.py` 的 5 处调用里 2 处原本已有，3 处改为先 assert 200 再解析；非流式两处（stream: False 与别名路由）未改，留作后续。
- 34dd6eb 给 `begin_approval` 加 flush 后，直接打服务层的两个单测因假 `_Session` 无 flush 失败（当时只跑了 `tests/db`）；两个假会话各补空 flush。教训：服务层改动提交前同时跑 `tests/unit` 与 `tests/db`。
- 结果：`tests/unit` 623 passed（无库）；纯测试改动，不重建镜像。

### 2027-01-02 · 待办 4①：审批超时单独错误码 + 脚本硬编码凭据清理 —— 已交付

- 新增 `ErrorCode.APPROVAL_TIMEOUT = 40903`（HTTP 409，与 40902 同状态码）：`begin_approval` 的超时分支改抛 40903，消息仍为「审批已超时，按拒绝处理」，不翻 running、只写一次 deny 审计。
- 语义：扫描前到达的晚到批准 → 40903（轮次仍 waiting_user，一分钟内由 approval_timeout 按超时收尾）；扫描收尾后的晚到批准 → 40902（轮次已 completed，不在等待）。
- `HTTP_STATUS` 加 409 映射；`approval_timeout` 模块说明同步。
- 验证：`tests/db/test_approval_timeout_db.py`、`tests/unit/test_chat_routes.py`、`tests/unit/test_constants.py` 同步到 40903；e2e `test_approval_timeout_e2e.py` 新增「拨表后、扫描前批准 → 40903」，收尾后 40902 与原文一致。
- 结果：`tests/unit` 633 passed、`tests/db` 111 passed、e2e 1 passed（同一注入下连跑，见 test-env.ps1）。
- `scripts/test-env.ps1` 不再含连接串：改为读 `deploy/.env` 口令与 compose 模板拼装两条 DSN 注入当前会话，不打印口令；旧口令已轮换。
- 部署：已重建。镜像 `myrag-backend:0.1`（Id `2ca14b936492`，label revision `bcafd7e`，构建于 2027-01-02 21:35）；重建前打回滚标签 `rollback-20270102-3` = 旧镜像 `65457c1d9bc7`（Rev 2ac8346，旧行为 40902）；按 L9 用法 `up -d api` 重建容器 `38ddae710271`（21:42），70 s 转 healthy、`/health` 200、启动日志无 Traceback/ERROR；线上现为 40903。
### 待办（按优先级）

1. 每请求回查 `users.role` 已交付（提交 a8aa9d5、e303ff9，见变更记录）；剩余：refresh 不轮换、无 `jti`。
2. `user_uuid` 对非 UUID `sub` 记 `None` 不拦截 —— 已修复（提交 a8aa9d5）：`lookup_principal` 对非 UUID `sub` 与查不到的用户统一 40101，请求到不了审计层。
3. `users` 表无 `role` CHECK、无 `is_active`；`audit_logs`/`sessions` 的 `user_id` 外键已为 `SET NULL`（base 迁移），删用户不会级联删审计。
4. 审批超时单独错误码 —— 已交付（见变更记录）；剩余：`start_turn` 对 readonly 拒建会话；`feedback_turn` 限角色。
5. 运维：`single.yml` 无迁移 one‑shot 服务，新迁移需手动 `docker compose run --rm api alembic upgrade head`；`rag_app` 口令改动需 `ALTER ROLE`（`10_app_role.sql` 仅首次初始化执行）；镜像 `/app/build/lib` 为构建残留可清理；建议补 `/readyz` 探针。
6. 测试：`parse_sse` 前的状态码断言已补（`tests/unit/test_chat_routes.py` 三处直接解析改为先断言 200，另两处原本已有）；`begin_approval` 加 flush 后两个服务层单测的假 `_Session` 补了空 flush；`tests/unit` 623 passed、`tests/db` 102 passed。pytest-asyncio fixture loop scope 告警已由 `asyncio_default_fixture_loop_scope = "function"` 处理，`tests/db` 全量无告警。
7. `begin_approval` 对已删除/不存在用户的 admin 令牌写审计撞外键 → 500 —— 已修复（提交 34dd6eb）：flush 捕 `IntegrityError` 返回 40101；回查 `users` 因租户 RLS 不可用，见变更记录。
