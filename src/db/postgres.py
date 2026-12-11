"""PostgreSQL 16：SQLAlchemy 2.x 异步引擎与表模型（SPEC §3.2）。

表：
- git_sync_logs : Git 同步审计日志
- documents     : 文档注册表（chip_model 为文本列 + 索引；已登记的芯片型号以此表为准）
- parent_chunks : 父块原文与块级 SHA-256 指纹（doc_id 外键 ON DELETE CASCADE）
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.config import get_settings


# =============================================================================
# ORM 模型
# =============================================================================
class Base(DeclarativeBase):
    pass


class GitSyncLog(Base):
    """Git 同步审计表：每次 GitWatcher 处理一个 commit 记录一行。"""

    __tablename__ = "git_sync_logs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    commit_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    modified_files: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    added_chunks_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    updated_chunks_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    deleted_chunks_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Document(Base):
    """文档注册表：一份勘误表 PDF / Markdown 对应一行。"""

    __tablename__ = "documents"

    doc_id: Mapped[str] = mapped_column(String(64), primary_key=True)  # 如 esp32-s3_errata
    # 文本列而非数据库枚举：新型号（ESP32-C5 等）可直接写入，无需 ALTER TYPE，也无需重启服务
    chip_model: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    md_file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    pdf_sha256: Mapped[Optional[str]] = mapped_column(String(64))
    last_commit_hash: Mapped[Optional[str]] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    parent_chunks: Mapped[list["ParentChunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,  # 交给数据库 ON DELETE CASCADE
    )


class ParentChunk(Base):
    """父块原文与块级指纹表：chunk_hash 用于块级增量比对。"""

    __tablename__ = "parent_chunks"

    parent_id: Mapped[str] = mapped_column(String(192), primary_key=True)  # {doc_id}#{errata_id}
    doc_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chip_model: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    module: Mapped[Optional[str]] = mapped_column(String(64), index=True)  # ADC / TWAI / RTC / USB / CPU ...
    errata_id: Mapped[str] = mapped_column(String(64), nullable=False)  # 3.14 / summary_matrix
    chunk_hash: Mapped[str] = mapped_column(String(64), nullable=False)  # sha256 hex
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_num: Mapped[Optional[int]] = mapped_column(Integer)

    document: Mapped[Document] = relationship(back_populates="parent_chunks")


EXPECTED_TABLES: tuple[str, ...] = ("git_sync_logs", "documents", "parent_chunks")


# =============================================================================
# 引擎 / 会话
# =============================================================================
def build_async_url() -> URL:
    """使用 URL.create 构造连接串，避免密码中的特殊字符破坏 DSN。"""
    s = get_settings()
    return URL.create(
        drivername="postgresql+asyncpg",
        username=s.postgres_user,
        password=s.postgres_password.get_secret_value(),
        host=s.postgres_host,
        port=s.postgres_port,
        database=s.postgres_db,
    )


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    s = get_settings()
    return create_async_engine(
        build_async_url(),
        pool_size=s.postgres_pool_size,
        max_overflow=s.postgres_max_overflow,
        pool_pre_ping=True,
        pool_recycle=1800,
    )


@lru_cache(maxsize=1)
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), expire_on_commit=False, autoflush=False)


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """事务性会话：正常退出自动 commit，异常自动 rollback。"""
    async with get_sessionmaker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def dispose_engine() -> None:
    if get_engine.cache_info().currsize:
        await get_engine().dispose()
        get_engine.cache_clear()
        get_sessionmaker.cache_clear()


# =============================================================================
# 初始化 / 健康检查
# =============================================================================
async def check_postgres_connection() -> str:
    """执行 SELECT version()，返回服务端版本字符串。"""
    async with get_engine().connect() as conn:
        result = await conn.execute(text("SELECT version()"))
        return str(result.scalar_one())


async def init_postgres(drop_existing: bool = False) -> None:
    """建表（幂等）。drop_existing=True 时先删除全部表（仅限开发环境）。

    同时执行幂等迁移：早期版本的 documents.chip_model 是 PostgreSQL 原生枚举，
    这里转换为文本列，使新型号无需改库即可入库。
    """
    async with get_engine().begin() as conn:
        if drop_existing:
            await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
        col_type = await conn.scalar(text(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_name = 'documents' AND column_name = 'chip_model'"))
        if col_type == "USER-DEFINED":
            await conn.execute(text(
                "ALTER TABLE documents ALTER COLUMN chip_model TYPE varchar(32) USING chip_model::text"))
            await conn.execute(text("DROP TYPE IF EXISTS chip_model_enum"))


async def registered_chip_models() -> list[str]:
    """已登记的芯片型号 = documents 表中出现过的型号（运行时芯片登记表的唯一来源）。"""
    async with get_sessionmaker()() as session:
        rows = await session.execute(select(Document.chip_model).distinct().order_by(Document.chip_model))
        return [str(r[0]) for r in rows.all()]


async def describe_postgres_schema() -> dict[str, Any]:
    """反射数据库实际结构：表 -> 列 / 外键 / 索引，用于初始化后校验。"""

    def _inspect(sync_conn: Any) -> dict[str, Any]:
        insp = inspect(sync_conn)
        schema: dict[str, Any] = {}
        for table in insp.get_table_names():
            schema[table] = {
                "columns": [c["name"] for c in insp.get_columns(table)],
                "foreign_keys": [
                    {
                        "columns": fk["constrained_columns"],
                        "refers_to": f"{fk['referred_table']}.{fk['referred_columns'][0]}",
                        "ondelete": (fk.get("options") or {}).get("ondelete"),
                    }
                    for fk in insp.get_foreign_keys(table)
                ],
                "indexes": sorted(ix["name"] for ix in insp.get_indexes(table) if ix.get("name")),
            }
        schema["__enums__"] = {e["name"]: e["labels"] for e in insp.get_enums()}
        schema["__column_types__"] = {
            f"{table}.{col['name']}": str(col["type"]) for table in schema if table != "__enums__"
            for col in insp.get_columns(table)
        }
        return schema

    async with get_engine().connect() as conn:
        return await conn.run_sync(_inspect)
