# myrag

## 单机部署（deploy/docker-compose.single.yml）

1. 在 deploy/.env 填入 compose 所需的密钥变量（该文件不入库）。
2. 首次启动前先创建数据卷：docker volume create myrag-single_data
   single.yml 以 external 方式引用该卷，它不随 compose down -v 删除。
3. 启动：docker compose -f deploy/docker-compose.single.yml --env-file deploy/.env up -d
   服务只绑定 127.0.0.1:8000，可用 curl http://127.0.0.1:8000/health 检查。

本地向量/重排模型清单见 deploy/models.container.yaml（只读挂载进容器）。
