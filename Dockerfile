# syntax=docker/dockerfile:1
# =============================================================================
# ESP32 Errata RAG - FastAPI 应用镜像 (rag-api 服务)
# PostgreSQL / Qdrant 使用官方镜像，由 docker-compose.yml 编排
# =============================================================================
FROM python:3.11-slim

# 可在构建时覆盖为国内镜像源，例如:
#   docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_INDEX_URL=https://pypi.org/simple
# docling 依赖 torch；默认走 CPU 轮子索引，避免拉取数 GB 的 CUDA 依赖
ARG PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL} \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# git          : GitPython 依赖系统 git 可执行文件 (Markdown GitOps 仓库)
# libgl1/glib  : docling 版面分析链路中 OpenCV 等组件的运行时依赖
# curl         : 容器健康检查 / 调试
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    # data/md_git_repo 以 volume 方式挂载 (宿主 uid 与容器 root 不一致)，放行 safe.directory
    && git config --global --add safe.directory '*'

# 先单独复制依赖清单，充分利用构建缓存
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY web ./web

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
