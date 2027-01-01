# 单机档镜像（single_laptop profile）。
# 模型不进镜像：运行时把本机模型目录挂到 /models，
# 容器内模型路径由 MODELS_YAML（指向容器版 models.yaml）或 CONFIG_ENV_* 覆盖指定（见 configs/models.yaml）。
# configs/ 与 alembic.ini 不进 wheel（pyproject packages.find 只含 app*），必须显式放回与 app/ 同级。
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    HF_HOME=/data/hf_cache

WORKDIR /app

# libgomp1：torch 运行时需要；apt 源换清华
RUN sed -i 's#deb.debian.org#mirrors.tuna.tsinghua.edu.cn#g' /etc/apt/sources.list.d/debian.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# 先装 torch cu128（与本机 2.11.0+cu128 对齐），再装应用与本地模型底座：
# sentence-transformers 见 torch 已满足不会拉 CPU 版。paddleocr/docling 未启用，不装。
COPY pyproject.toml ./
RUN pip install --upgrade pip && pip install "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl" --timeout 120 --retries 10 --resume-retries 20
COPY app ./app
RUN pip install . "sentence-transformers>=3.0"

COPY configs ./configs
COPY alembic.ini ./

RUN useradd -m -u 1000 appuser \
 && mkdir -p /data/objects /data/chroma /data/hf_cache \
 && chown -R appuser:appuser /app /data
USER appuser

EXPOSE 8000
# 迁移不在 CMD 里：由 compose 的 one-shot 容器先执行 `alembic upgrade head`（cwd=/app，alembic.ini 的 prepend_sys_path=.）
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
