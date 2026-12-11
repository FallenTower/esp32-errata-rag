"""全局配置：基于 Pydantic Settings 从环境变量 / 项目根目录 .env 加载。

设计约束（SPEC §2）：
- 所有模型名 (CHAT_MODEL / EMBEDDING_MODEL / RERANK_MODEL) 必须来自环境变量，
  代码中不提供任何默认模型名，缺失即启动失败。
- 容器内 docker-compose 会把 POSTGRES_HOST / QDRANT_HOST 覆盖为服务名
  (postgres / qdrant)；在宿主机直接运行脚本时这些服务名无法解析，
  此时自动回退到 localhost（端口已由 compose 映射到宿主机）。
- 相对路径 (RAW_PDF_DIR / MD_GIT_REPO_DIR) 一律以项目根目录为基准解析，
  与当前工作目录无关。
"""

from __future__ import annotations

import logging
import re
import socket
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ChipModel(str, Enum):
    """SPEC 覆盖的 9 款芯片型号：内置基线，供评测集与初始化自检使用。

    运行时“已登记的芯片”以 documents 表为准（可在页面增删，无需改代码或重启），
    新型号只要符合 CHIP_NAME_RE 的命名形式即可入库。
    """

    ESP32 = "ESP32"
    ESP32_S2 = "ESP32-S2"
    ESP32_C3 = "ESP32-C3"
    ESP32_S3 = "ESP32-S3"
    ESP32_C2 = "ESP32-C2"
    ESP32_C6 = "ESP32-C6"
    ESP32_H2 = "ESP32-H2"
    ESP32_P4 = "ESP32-P4"
    ESP32_S31 = "ESP32-S31"


# 芯片型号的规范形式：ESP32 或 ESP32-<一个大写字母><1~2 位数字>（ESP32-C5 / ESP32-C61）
CHIP_NAME_RE = re.compile(r"^ESP32(?:-[A-Z]\d{1,2})?$")


def canonical_chip_model(suffix: Optional[str]) -> Optional[str]:
    """把文件名 / 正则中的后缀规范化为型号：'s3' → 'ESP32-S3'，空 → 'ESP32'；形式非法返回 None。"""
    value = "ESP32" if not suffix else f"ESP32-{suffix.strip().upper()}"
    return value if CHIP_NAME_RE.fullmatch(value) else None


def _resolve_service_host(host: str) -> str:
    """服务名可解析则原样返回，否则回退 localhost（宿主机调试场景）。"""
    if host in _LOCAL_HOSTS:
        return host
    try:
        socket.getaddrinfo(host, None)
        return host
    except socket.gaierror:
        logger.warning("Host '%s' 无法解析，回退至 localhost（宿主机运行模式）", host)
        return "localhost"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------------- 阿里云百炼 DashScope ----------------
    dashscope_api_key: SecretStr
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    dashscope_rerank_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )

    # 模型名：无默认值，必须由 .env 提供（严禁硬编码）
    chat_model: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    rerank_model: str = Field(min_length=1)
    embedding_dim: int = Field(default=1024, gt=0, le=8192)

    # ---------------- PostgreSQL ----------------
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, gt=0, lt=65536)
    postgres_pool_size: int = Field(default=10, gt=0)
    postgres_max_overflow: int = Field(default=20, ge=0)

    # ---------------- Qdrant ----------------
    qdrant_host: str = "localhost"
    qdrant_port: int = Field(default=6333, gt=0, lt=65536)
    qdrant_timeout: int = Field(default=30, gt=0)
    qdrant_children_collection: str = "errata_children"
    qdrant_cache_collection: str = "query_cache"

    # ---------------- 数据路径 ----------------
    raw_pdf_dir: Path = Path("./data/raw_pdfs")
    md_git_repo_dir: Path = Path("./data/md_git_repo")

    # ---------------- ETL：Docling 解析 ----------------
    # HuggingFace 镜像：Docling 首次拉取版面分析 / TableFormer 权重时使用
    hf_endpoint: str = "https://hf-mirror.com"
    docling_num_threads: int = Field(default=8, gt=0)
    # Docling 解析结果 (DoclingDocument JSON) 缓存目录，按 PDF SHA-256 命中
    docling_cache_dir: Path = Path("./.cache/docling")

    # ---------------- ETL：分块与向量化 ----------------
    child_chunk_target_chars: int = Field(default=360, gt=50)
    child_chunk_max_chars: int = Field(default=720, gt=100)
    embedding_batch_size: int = Field(default=10, gt=0, le=100)  # 百炼兼容接口单批上限 10
    embedding_concurrency: int = Field(default=4, gt=0, le=32)
    # BM25 文档侧参数；avg_doc_len 取固定常数，保证增量写入时历史稀疏向量无需重算
    bm25_k1: float = Field(default=1.2, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    bm25_avg_doc_len: float = Field(default=160.0, gt=0)

    # ---------------- 在线检索（SPEC §4）----------------
    dense_top_k: int = Field(default=20, gt=0, le=100)  # Dense 路召回数
    sparse_top_k: int = Field(default=20, gt=0, le=100)  # BM25 稀疏路召回数
    rrf_k: int = Field(default=60, gt=0)  # RRF 平滑常数：score = Σ 1 / (k + rank)
    rrf_top_n: int = Field(default=15, gt=0, le=50)  # RRF 初筛保留候选子块数
    rerank_top_n: int = Field(default=5, gt=0, le=20)  # Cross-Encoder 精排截取数
    rerank_timeout: float = Field(default=20.0, gt=0)
    confidence_threshold: float = Field(default=0.40, ge=0, le=1)  # Top-1 精排分低于此值拒答
    context_min_score: float = Field(default=0.40, ge=0, le=1)  # 低于此分的父块不进入 LLM 上下文（降噪）

    # ---------------- 双校验语义缓存 ----------------
    cache_similarity_threshold: float = Field(default=0.94, gt=0, le=1)
    cache_ttl_seconds: int = Field(default=86400, gt=0)
    cache_l1_maxsize: int = Field(default=1024, gt=0)

    # ---------------- 生成 ----------------
    chat_temperature: float = Field(default=0.1, ge=0, le=2)
    chat_max_tokens: int = Field(default=1500, gt=0)
    chat_timeout: float = Field(default=120.0, gt=0)

    # ---------------- 管理端点鉴权（为空则不鉴权，仅限本地开发）----------------
    admin_token: Optional[SecretStr] = None

    @field_validator("raw_pdf_dir", "md_git_repo_dir", "docling_cache_dir", mode="after")
    @classmethod
    def _resolve_project_path(cls, v: Path) -> Path:
        return v if v.is_absolute() else (PROJECT_ROOT / v).resolve()

    @model_validator(mode="after")
    def _fallback_hosts(self) -> "Settings":
        self.postgres_host = _resolve_service_host(self.postgres_host)
        self.qdrant_host = _resolve_service_host(self.qdrant_host)
        return self

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    def safe_summary(self) -> dict[str, object]:
        """脱敏后的配置摘要（用于日志 / 初始化脚本输出）。"""
        key = self.dashscope_api_key.get_secret_value()
        return {
            "dashscope_api_key": f"{key[:4]}****{key[-4:]}" if len(key) > 8 else "****",
            "chat_model": self.chat_model,
            "embedding_model": self.embedding_model,
            "rerank_model": self.rerank_model,
            "embedding_dim": self.embedding_dim,
            "postgres": f"{self.postgres_user}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}",
            "qdrant": self.qdrant_url,
            "qdrant_collections": [self.qdrant_children_collection, self.qdrant_cache_collection],
            "raw_pdf_dir": str(self.raw_pdf_dir),
            "md_git_repo_dir": str(self.md_git_repo_dir),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程级单例，首次调用时读取并校验环境变量。"""
    return Settings()  # type: ignore[call-arg]
