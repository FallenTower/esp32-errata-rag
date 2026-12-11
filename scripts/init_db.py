"""Milestone 1 初始化与验证脚本：PostgreSQL 建表 + Qdrant 双集合创建。

用法（项目根目录下）：
    python scripts/init_db.py            # 幂等初始化 + 校验
    python scripts/init_db.py --reset    # 先删除全部表与集合再重建（仅限开发环境，数据会丢失）

退出码：全部校验通过返回 0，否则返回 1。
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client import models  # noqa: E402
from sqlalchemy import delete, func, insert, select  # noqa: E402

from src.config import ChipModel, get_settings  # noqa: E402
from src.db import postgres as pg  # noqa: E402
from src.db import qdrant_client as qd  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # 屏蔽 qdrant-client 逐条 HTTP 请求日志
log = logging.getLogger("init_db")

PROBE_DOC_ID = "__init_probe__"


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append((name, ok, detail))
        (log.info if ok else log.error)("[%s] %s %s", "PASS" if ok else "FAIL", name, detail)

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.rows)

    def print(self) -> None:
        width = max(len(n) for n, _, _ in self.rows)
        print("\n" + "=" * 78)
        print(" Milestone 1 验证报告")
        print("=" * 78)
        for name, ok, detail in self.rows:
            print(f" {'✅' if ok else '❌'} {name.ljust(width)}  {detail}")
        print("=" * 78)
        print(f" 结果: {'ALL PASSED' if self.ok else 'FAILED'}\n")


async def wait_for(name: str, probe: Callable[[], Awaitable[str]], timeout: float = 60) -> str:
    """服务刚启动时可能尚未就绪，循环重试直至超时。"""
    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        attempt += 1
        try:
            return await probe()
        except Exception as exc:  # noqa: BLE001
            if time.monotonic() >= deadline:
                raise
            log.warning("%s 尚未就绪 (第 %d 次): %s", name, attempt, exc.__class__.__name__)
            await asyncio.sleep(2)


# =============================================================================
# PostgreSQL
# =============================================================================
async def verify_postgres(report: Report, reset: bool) -> None:
    version = await wait_for("PostgreSQL", pg.check_postgres_connection)
    report.add("PG 连接", True, version.split(",")[0])

    if reset:
        log.warning("--reset: 删除并重建全部 PostgreSQL 表")
    await pg.init_postgres(drop_existing=reset)

    schema = await pg.describe_postgres_schema()
    expected_cols = {
        "git_sync_logs": {"id", "commit_hash", "modified_files", "added_chunks_count",
                          "updated_chunks_count", "deleted_chunks_count", "synced_at"},
        "documents": {"doc_id", "chip_model", "md_file_path", "pdf_sha256",
                      "last_commit_hash", "updated_at"},
        "parent_chunks": {"parent_id", "doc_id", "chip_model", "module", "errata_id",
                          "chunk_hash", "content", "page_num"},
    }
    for table, cols in expected_cols.items():
        actual = set(schema.get(table, {}).get("columns", []))
        missing = cols - actual
        report.add(f"PG 表 {table}", table in schema and not missing,
                   f"{len(actual)} 列" if not missing else f"缺少列: {sorted(missing)}")

    fks = schema.get("parent_chunks", {}).get("foreign_keys", [])
    cascade_ok = any(fk["refers_to"] == "documents.doc_id" and
                     str(fk["ondelete"]).upper() == "CASCADE" for fk in fks)
    report.add("PG 外键 parent_chunks.doc_id", cascade_ok, "→ documents.doc_id ON DELETE CASCADE")

    # documents.chip_model 已由原生枚举改为文本列：新型号无需 ALTER TYPE 即可入库
    col_type = schema.get("__column_types__", {}).get("documents.chip_model", "")
    report.add("PG 列 documents.chip_model 为文本列", col_type.upper().startswith("VARCHAR"),
               f"类型 {col_type or '未知'}")

    # 冒烟：事务内写入文档 + 父块，删除文档验证级联，最后整体回滚（不留脏数据）
    engine = pg.get_engine()
    async with engine.connect() as conn:
        trans = await conn.begin()
        try:
            await conn.execute(insert(pg.Document).values(
                doc_id=PROBE_DOC_ID, chip_model=ChipModel.ESP32_S3,
                md_file_path="probe.md", pdf_sha256="0" * 64,
            ))
            await conn.execute(insert(pg.ParentChunk).values(
                parent_id=f"{PROBE_DOC_ID}#3.10", doc_id=PROBE_DOC_ID, chip_model="ESP32-S3",
                module="ADC", errata_id="3.10", chunk_hash="f" * 64, content="probe", page_num=1,
            ))
            await conn.execute(delete(pg.Document).where(pg.Document.doc_id == PROBE_DOC_ID))
            left = (await conn.execute(
                select(func.count()).select_from(pg.ParentChunk)
                .where(pg.ParentChunk.doc_id == PROBE_DOC_ID)
            )).scalar_one()
            report.add("PG 冒烟 写入/级联删除", left == 0, "事务内验证后已回滚")
        finally:
            await trans.rollback()


# =============================================================================
# Qdrant
# =============================================================================
def _probe_dense(dim: int) -> list[float]:
    rnd = random.Random(42)
    return [rnd.uniform(-1, 1) for _ in range(dim)]


async def _smoke_collection(name: str, with_sparse: bool) -> tuple[bool, str]:
    client = qd.get_qdrant_client()
    dim = get_settings().embedding_dim
    pid = str(uuid.uuid4())
    dense = _probe_dense(dim)
    sparse = models.SparseVector(indices=[7, 42, 1024], values=[1.2, 0.8, 0.5])
    vector: dict[str, Any] = {qd.DENSE_VECTOR_NAME: dense}
    if with_sparse:
        vector[qd.SPARSE_VECTOR_NAME] = sparse
    chip_filter = models.Filter(must=[models.FieldCondition(
        key="chip_model", match=models.MatchAny(any=["ESP32-S3"]))])

    await client.upsert(name, wait=True, points=[models.PointStruct(
        id=pid, vector=vector,
        payload={"chip_model": "ESP32-S3", "doc_id": PROBE_DOC_ID, "created_at": int(time.time())},
    )])
    try:
        hits = (await client.query_points(name, query=dense, using=qd.DENSE_VECTOR_NAME,
                                          query_filter=chip_filter, limit=1)).points
        ok = bool(hits) and str(hits[0].id) == pid
        detail = f"dense 命中 score={hits[0].score:.4f}" if hits else "dense 未命中"
        if with_sparse:
            s_hits = (await client.query_points(name, query=sparse, using=qd.SPARSE_VECTOR_NAME,
                                                query_filter=chip_filter, limit=1)).points
            ok = ok and bool(s_hits) and str(s_hits[0].id) == pid
            detail += ", sparse 命中" if s_hits else ", sparse 未命中"
    finally:
        await client.delete(name, points_selector=models.PointIdsList(points=[pid]), wait=True)
    left = await client.retrieve(name, ids=[pid])
    return ok and not left, detail + ("，探针已删除" if not left else "，探针残留!")


async def verify_qdrant(report: Report, reset: bool) -> None:
    s = get_settings()
    version = await wait_for("Qdrant", qd.check_qdrant_connection)
    report.add("Qdrant 连接", True, f"v{version} @ {s.qdrant_url}")

    if reset:
        log.warning("--reset: 删除并重建 Qdrant 集合")
    created = await qd.init_qdrant(recreate=reset)

    children = await qd.describe_collection(s.qdrant_children_collection)
    dense = children["dense"].get(qd.DENSE_VECTOR_NAME, {})
    sparse = children["sparse"].get(qd.SPARSE_VECTOR_NAME, {})
    ok = (dense.get("size") == s.embedding_dim and dense.get("distance") == "Cosine"
          and sparse.get("modifier") == "idf"
          and set(qd.CHILDREN_PAYLOAD_INDEXES) <= set(children["payload_indexes"]))
    report.add(
        f"Qdrant 集合 {s.qdrant_children_collection}", ok,
        f"{'新建' if created[s.qdrant_children_collection] else '已存在'} | "
        f"dense={dense.get('size')}/{dense.get('distance')} sparse(modifier={sparse.get('modifier')}) "
        f"| 索引={sorted(children['payload_indexes'])}",
    )

    cache = await qd.describe_collection(s.qdrant_cache_collection)
    c_dense = cache["dense"].get(qd.DENSE_VECTOR_NAME, {})
    ok = (c_dense.get("size") == s.embedding_dim and c_dense.get("distance") == "Cosine"
          and set(qd.CACHE_PAYLOAD_INDEXES) <= set(cache["payload_indexes"]))
    report.add(
        f"Qdrant 集合 {s.qdrant_cache_collection}", ok,
        f"{'新建' if created[s.qdrant_cache_collection] else '已存在'} | "
        f"dense={c_dense.get('size')}/{c_dense.get('distance')} | 索引={sorted(cache['payload_indexes'])}",
    )

    ok, detail = await _smoke_collection(s.qdrant_children_collection, with_sparse=True)
    report.add("Qdrant 冒烟 混合向量读写", ok, detail)
    ok, detail = await _smoke_collection(s.qdrant_cache_collection, with_sparse=False)
    report.add("Qdrant 冒烟 缓存向量读写", ok, detail)


# =============================================================================
async def main(reset: bool) -> int:
    report = Report()
    try:
        settings = get_settings()
    except Exception as exc:  # noqa: BLE001
        log.error("配置加载失败，请检查 .env: %s", exc)
        return 1

    log.info("配置摘要: %s", settings.safe_summary())
    try:
        for step in (verify_postgres, verify_qdrant):
            try:
                await step(report, reset)
            except Exception as exc:  # noqa: BLE001
                log.exception("%s 执行异常", step.__name__)
                report.add(step.__name__, False, f"{exc.__class__.__name__}: {exc}")
    finally:
        await pg.dispose_engine()
        await qd.close_qdrant_client()

    report.print()
    return 0 if report.ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="初始化 PostgreSQL 表与 Qdrant 双集合并校验")
    parser.add_argument("--reset", action="store_true", help="删除并重建全部表与集合（数据会丢失）")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.reset)))
