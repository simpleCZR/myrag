# myrag

## 单机部署（deploy/docker-compose.single.yml）

1. 在 deploy/.env 填入 compose 所需的密钥变量（该文件不入库）。
2. 首次启动前先创建数据卷：docker volume create myrag-single_data
   single.yml 以 external 方式引用该卷，它不随 compose down -v 删除。
3. 启动：docker compose -f deploy/docker-compose.single.yml --env-file deploy/.env up -d
   服务只绑定 127.0.0.1:8000，可用 curl http://127.0.0.1:8000/health 检查。

本地向量/重排模型清单见 deploy/models.container.yaml（只读挂载进容器）。

## 安全与启动顺序

- `deploy/.env` 不入库；模板见 `deploy/.env.example`。
- `rag` 仅用于迁移，应用运行使用受 RLS 约束的 `rag_app`；口令由 `deploy/.env` 提供，`deploy/init-dev/10_app_role.sql` 经 `\getenv` 读取，不落值。
- 历史提交中曾含开发口令，已全部轮换失效；不改写 git 历史。
- 启动顺序：先 `docker compose -f deploy/docker-compose.dev.yml up -d`（pg/redis），再 `docker compose -f deploy/docker-compose.single.yml up -d`（api）。新机器先 `docker volume create myrag-single_data`。
- 端口只发布到 `127.0.0.1`，勿改 `0.0.0.0`。
- 本地跑 pytest / 直连数据库：`. scripts\test-env.ps1` 把 deploy\.env 里的两条 DSN 注入当前 PowerShell 会话（不写注册表、不打印口令）。
- 配置里的数据库 DSN 不得是占位值（`rag:rag`、`pg-host` 等），进程启动时直接拒绝；凭据只经 `CONFIG_ENV_DATABASE__*` 注入，不进 yaml。
