"""Git Commit 管理与基于 chunk_hash 的块级增量 Upsert 引擎（SPEC §3.1）。

GitWatcher：以 git_sync_logs 中最后一次成功同步的 commit 为基线，git diff 到 HEAD 定位变更的 *_errata.md；
            HEAD 未变化时直接返回（0 次数据库写入、0 次 Embedding 调用）。
块级 Diff ：变更文档按 `##` 勘误条目切分父块，与 PostgreSQL 中 {parent_id: chunk_hash} 比对：
  [Unchanged]          哈希一致            → 跳过（0 Embedding、0 写入）
  [Meta-only]          哈希一致但页码漂移  → 仅更新 PG 行与 Qdrant payload（0 Embedding）
  [Deleted / Modified] 旧哈希失效          → Qdrant 按 parent_id 精确删除旧子块 + PG 删除 / 覆盖旧父块
  [Added / Modified]   新哈希              → 切分子块 → Dense + BM25 向量化 → 写 Qdrant → 写 PG
  任一父块增删改 → 清理该芯片的语义缓存 (query_cache)。

写入顺序与一致性：先完成全部向量化（失败则本文档零写入）→ Qdrant → PG 事务提交 → 缓存失效。
PG 是“已同步”状态的唯一权威：若 Qdrant 写完而 PG 提交失败，下次同步因哈希不一致会自动重做；
子块 point id 为 uuid5(parent_id::序号)，重做即幂等覆盖。
"""

from __future__ import annotations

import fnmatch
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from git import Actor, Repo
from git.exc import BadName, GitCommandError
from qdrant_client import models
from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config import Settings, get_settings
from src.db import postgres as pg
from src.db import qdrant_client as qd
from src.ingestion.chunker import ChildChunk, ParentChunk, parse_markdown, split_child_chunks
from src.ingestion.vectorizer import BM25SparseEncoder, DenseEmbedder

log = logging.getLogger(__name__)

ERRATA_GLOB = "*_errata.md"
ETL_ACTOR = Actor("esp32-rag-etl", "etl@esp32-rag.local")
QDRANT_UPSERT_BATCH = 64


# =============================================================================
# Markdown Git 仓库
# =============================================================================
class MarkdownGitRepo:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.repo = Repo(self.path) if (self.path / ".git").exists() else Repo.init(self.path)

    def head(self) -> Optional[str]:
        try:
            return self.repo.head.commit.hexsha
        except ValueError:  # 尚无任何提交
            return None

    def commit_all(self, message: str, actor: Actor = ETL_ACTOR) -> Optional[str]:
        """暂存全部变更并提交；无变更时返回 None。"""
        self.repo.git.add("-A")
        index = self.repo.index
        has_changes = bool(index.diff("HEAD")) if self.head() else bool(index.entries)
        if not has_changes:
            return None
        return index.commit(message, author=actor, committer=actor).hexsha

    def revert(self, sha: str) -> str:
        self.repo.git.revert("--no-edit", sha)
        return self.head() or ""

    def list_errata_files(self, rev: str = "HEAD") -> list[str]:
        out = self.repo.git.ls_tree("-r", "--name-only", rev)
        return sorted(p for p in out.splitlines() if "/" not in p and fnmatch.fnmatch(p, ERRATA_GLOB))

    def changed_files(self, since: Optional[str], until: str) -> dict[str, str]:
        """{path: A|M|D}；since 为空或已不在历史中（如被 rebase）时回退为全量。"""
        if since:
            try:
                self.repo.commit(since)
                out = self.repo.git.diff("--name-status", "--no-renames", since, until, "--", ERRATA_GLOB)
                return {line.split("\t", 1)[1]: line[0] for line in out.splitlines() if "\t" in line}
            except (BadName, ValueError, GitCommandError):
                log.warning("上次同步提交 %s 不在仓库历史中，回退为全量比对", since)
        return {p: "A" for p in self.list_errata_files(until)}

    def read_file(self, path: str, rev: str = "HEAD") -> str:
        """读取指定提交中的文件内容（以 Git 固化基线为准，而非工作区）。"""
        return self.repo.git.show(f"{rev}:{path}")


# =============================================================================
# 统计
# =============================================================================
@dataclass
class DocSyncStats:
    doc_id: str
    path: str
    chip_model: str = ""
    action: str = "unchanged"  # created | updated | unchanged | removed | failed
    parents_total: int = 0
    children_total: int = 0
    added: int = 0
    updated: int = 0
    deleted: int = 0
    unchanged: int = 0
    meta_updated: int = 0
    children_upserted: int = 0
    embedding_calls: int = 0
    embedded_texts: int = 0
    pg_rows_written: int = 0
    qdrant_writes: int = 0
    seconds: float = 0.0
    error: str = ""
    changed_parent_ids: list[str] = field(default_factory=list)


@dataclass
class SyncReport:
    mode: str  # noop | incremental | full_scan
    head: Optional[str]
    base: Optional[str]
    docs: list[DocSyncStats] = field(default_factory=list)
    log_id: Optional[int] = None
    seconds: float = 0.0

    def total(self, attr: str) -> int:
        return sum(int(getattr(d, attr)) for d in self.docs)

    @property
    def ok(self) -> bool:
        return all(d.action != "failed" for d in self.docs)

    @property
    def changed_chunks(self) -> int:
        return self.total("added") + self.total("updated") + self.total("deleted")


# =============================================================================
# 增量管线
# =============================================================================
class GitOpsPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[DenseEmbedder] = None,
        sparse: Optional[BM25SparseEncoder] = None,
    ) -> None:
        self.s = settings or get_settings()
        self.repo = MarkdownGitRepo(self.s.md_git_repo_dir)
        self.embedder = embedder or DenseEmbedder(self.s)
        self.sparse = sparse or BM25SparseEncoder(self.s)

    async def close(self) -> None:
        await self.embedder.close()

    # ---- 状态查询 ----
    async def last_synced_commit(self) -> Optional[str]:
        async with pg.get_sessionmaker()() as session:
            stmt = select(pg.GitSyncLog.commit_hash).order_by(pg.GitSyncLog.id.desc()).limit(1)
            return (await session.execute(stmt)).scalar_one_or_none()

    async def _registered_docs(self) -> dict[str, pg.Document]:
        async with pg.get_sessionmaker()() as session:
            rows = (await session.execute(select(pg.Document))).scalars().all()
            return {r.md_file_path: r for r in rows}

    # ---- 主流程 ----
    async def sync(self, full_scan: bool = False) -> SyncReport:
        t0 = time.perf_counter()
        head = self.repo.head()
        if head is None:
            raise RuntimeError("Markdown 仓库尚无提交，请先执行 PDF 解析与 Git 提交")
        base = await self.last_synced_commit()
        if base == head and not full_scan:
            return SyncReport("noop", head, base, seconds=time.perf_counter() - t0)

        registered = await self._registered_docs()
        head_files = self.repo.list_errata_files(head)
        if full_scan:
            changes = {p: "M" for p in head_files}
        else:
            changes = self.repo.changed_files(base, head)
            for p in head_files:  # 防御：上次同步中途失败、从未入库的文档
                if p not in registered:
                    changes.setdefault(p, "A")
        for p in registered:
            if p not in head_files:
                changes[p] = "D"

        report = SyncReport("full_scan" if full_scan else "incremental", head, base)
        for path, status in sorted(changes.items()):
            if status == "D":
                report.docs.append(await self._remove_document(path, registered[path]))
            else:
                report.docs.append(await self._sync_document(path, head, registered.get(path)))

        if report.ok and (head != base or report.changed_chunks or report.total("meta_updated")):
            report.log_id = await self._write_sync_log(report)
        report.seconds = time.perf_counter() - t0
        return report

    # ---- 单文档 ----
    @staticmethod
    def _parent_row(p: ParentChunk) -> dict[str, Any]:
        return dict(parent_id=p.parent_id, doc_id=p.doc_id, chip_model=p.chip_model, module=p.module,
                    errata_id=p.errata_id, chunk_hash=p.chunk_hash, content=p.content, page_num=p.page_num)

    @staticmethod
    def _payload(p: ParentChunk, c: ChildChunk) -> dict[str, Any]:
        return dict(chip_model=p.chip_model, doc_id=p.doc_id, parent_id=p.parent_id, errata_id=p.errata_id,
                    module=p.module, page_num=p.page_num, child_index=c.child_index,
                    chunk_hash=p.chunk_hash, text=c.text)

    async def _sync_document(self, path: str, head: str, doc_row: Optional[pg.Document]) -> DocSyncStats:
        t0 = time.perf_counter()
        st = DocSyncStats(doc_id=Path(path).stem, path=path)
        try:
            md = parse_markdown(self.repo.read_file(path, head))
            st.doc_id, st.chip_model = md.doc_id, md.chip_model
            new = {p.parent_id: p for p in md.parents}
            if not new:  # 空文档 / 版式无法识别：拒绝入库，避免一个没有任何勘误条目的“空壳”登记芯片
                raise ValueError("未解析出任何勘误条目（PDF 可能为空或版式无法识别）")
            children = {pid: split_child_chunks(p) for pid, p in new.items()}
            st.parents_total = len(new)
            st.children_total = sum(len(c) for c in children.values())

            async with pg.get_sessionmaker()() as session:
                stmt = select(pg.ParentChunk.parent_id, pg.ParentChunk.chunk_hash, pg.ParentChunk.page_num,
                              pg.ParentChunk.module).where(pg.ParentChunk.doc_id == md.doc_id)
                old = {r.parent_id: r for r in (await session.execute(stmt)).all()}

            added = [pid for pid in new if pid not in old]
            deleted = [pid for pid in old if pid not in new]
            modified = [pid for pid in new if pid in old and old[pid].chunk_hash != new[pid].chunk_hash]
            meta_only = [pid for pid in new if pid in old and old[pid].chunk_hash == new[pid].chunk_hash
                         and (old[pid].page_num != new[pid].page_num or old[pid].module != new[pid].module)]
            st.added, st.updated, st.deleted = len(added), len(modified), len(deleted)
            st.unchanged, st.meta_updated = len(new) - len(added) - len(modified), len(meta_only)
            doc_dirty = (doc_row is None or doc_row.pdf_sha256 != md.meta.get("pdf_sha256")
                         or doc_row.md_file_path != path)
            if not (added or modified or deleted or meta_only or doc_dirty):
                return st  # 块级全部命中：0 Embedding、0 写入

            # 1) 向量化（先于任何写操作）
            upsert_ids = added + modified
            todo = [c for pid in upsert_ids for c in children[pid]]
            calls0, texts0 = self.embedder.stats.calls, self.embedder.stats.texts
            dense = await self.embedder.embed([c.text for c in todo])
            sparse = self.sparse.encode_documents([c.text for c in todo])
            st.embedding_calls = self.embedder.stats.calls - calls0
            st.embedded_texts = self.embedder.stats.texts - texts0
            points = [
                models.PointStruct(
                    id=c.point_id,
                    vector={qd.DENSE_VECTOR_NAME: d, qd.SPARSE_VECTOR_NAME: sp},
                    payload=self._payload(new[c.parent_id], c),
                )
                for c, d, sp in zip(todo, dense, sparse)
            ]

            # 2) Qdrant：按 parent_id 精确删除旧子块 → 写入新子块 → 元数据修正
            stale = modified + deleted
            if stale:
                await qd.delete_children_by_parent_ids(stale)
                st.qdrant_writes += 1
            if points:
                st.children_upserted = await qd.upsert_children(points, QDRANT_UPSERT_BATCH)
                st.qdrant_writes += math.ceil(len(points) / QDRANT_UPSERT_BATCH)
            for pid in meta_only:
                await qd.set_children_payload(pid, {"page_num": new[pid].page_num, "module": new[pid].module})
                st.qdrant_writes += 1

            # 3) PostgreSQL 单事务
            async with pg.session_scope() as session:
                doc_values = dict(doc_id=md.doc_id, chip_model=md.chip_model, md_file_path=path,
                                  pdf_sha256=md.meta.get("pdf_sha256"), last_commit_hash=head)
                stmt = pg_insert(pg.Document).values(**doc_values)
                await session.execute(stmt.on_conflict_do_update(
                    index_elements=[pg.Document.doc_id],
                    set_={**{k: v for k, v in doc_values.items() if k != "doc_id"}, "updated_at": func.now()},
                ))
                st.pg_rows_written += 1
                if deleted:
                    res = await session.execute(delete(pg.ParentChunk).where(pg.ParentChunk.parent_id.in_(deleted)))
                    st.pg_rows_written += res.rowcount or 0
                if upsert_ids:
                    ins = pg_insert(pg.ParentChunk).values([self._parent_row(new[pid]) for pid in upsert_ids])
                    cols = ("doc_id", "chip_model", "module", "errata_id", "chunk_hash", "content", "page_num")
                    await session.execute(ins.on_conflict_do_update(
                        index_elements=[pg.ParentChunk.parent_id], set_={c: ins.excluded[c] for c in cols}))
                    st.pg_rows_written += len(upsert_ids)
                for pid in meta_only:
                    await session.execute(update(pg.ParentChunk).where(pg.ParentChunk.parent_id == pid)
                                          .values(page_num=new[pid].page_num, module=new[pid].module))
                    st.pg_rows_written += 1

            # 4) 该芯片的语义缓存失效
            if added or modified or deleted:
                await qd.invalidate_cache_for_chips([md.chip_model])
                st.qdrant_writes += 1

            st.action = "created" if doc_row is None else "updated"
            st.changed_parent_ids = sorted(added + modified + deleted)
            return st
        except Exception as exc:  # noqa: BLE001
            log.exception("同步 %s 失败", path)
            st.action, st.error = "failed", f"{type(exc).__name__}: {exc}"
            return st
        finally:
            st.seconds = time.perf_counter() - t0

    async def _remove_document(self, path: str, doc_row: pg.Document) -> DocSyncStats:
        t0 = time.perf_counter()
        st = DocSyncStats(doc_id=doc_row.doc_id, path=path, chip_model=str(doc_row.chip_model))
        try:
            await qd.delete_children_by_doc_id(doc_row.doc_id)
            async with pg.session_scope() as session:
                n = (await session.execute(select(func.count()).select_from(pg.ParentChunk)
                                           .where(pg.ParentChunk.doc_id == doc_row.doc_id))).scalar_one()
                await session.execute(delete(pg.Document).where(pg.Document.doc_id == doc_row.doc_id))
            await qd.invalidate_cache_for_chips([st.chip_model])
            st.action, st.deleted, st.pg_rows_written, st.qdrant_writes = "removed", n, n + 1, 2
        except Exception as exc:  # noqa: BLE001
            log.exception("移除文档 %s 失败", path)
            st.action, st.error = "failed", f"{type(exc).__name__}: {exc}"
        st.seconds = time.perf_counter() - t0
        return st

    async def _write_sync_log(self, report: SyncReport) -> int:
        async with pg.session_scope() as session:
            row = pg.GitSyncLog(
                commit_hash=report.head,
                modified_files=[d.path for d in report.docs if d.action != "unchanged"],
                added_chunks_count=report.total("added"),
                updated_chunks_count=report.total("updated"),
                deleted_chunks_count=report.total("deleted"),
            )
            session.add(row)
            await session.flush()
            return int(row.id)
