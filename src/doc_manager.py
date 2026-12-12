"""文档管理：按 data/raw_pdfs 文件夹中的实际 PDF 更新库（新增 / 更新 / 移除）。

设计要点
--------
- 文件夹是唯一事实来源：增删改 PDF 都直接在该文件夹里进行，网页只提供“更新资料”按钮。
  点击后，新放入的 PDF 入库；内容变化的 PDF 重新入库；文件夹里已不存在的芯片，其文档从库中移除。
- 移除会删除对应的 Markdown 文件（内容仍保留在嵌套 Git 仓库的历史里）。
  把 PDF 放回文件夹再点一次更新即可恢复。
- 文件夹中存在无法识别芯片型号的 PDF 时，更新会被拒绝并提示重命名，避免误删库中文档。
- 更新任务以子进程运行 scripts/run_etl_and_sync.py，与命令行手工更新是同一个入口：
  解析、提交、同步、一致性校验只有一份实现；Docling / torch 的内存与事件循环也由此和问答服务隔离。
- 同一时刻只允许一个更新任务，并与 /api/v1/admin/sync 共用一把锁，避免两个进程同时写库。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from sqlalchemy import func, select

from src.config import PROJECT_ROOT, Settings, get_settings
from src.db import postgres as pg
from src.ingestion import metadata_extractor as mx

MAX_TASKS = 20
UPDATE_SCRIPT = PROJECT_ROOT / "scripts" / "run_etl_and_sync.py"
RESULT_DIR = PROJECT_ROOT / ".cache" / "doc_updates"

# 本地 PDF 与库中文档的一致性状态
STATUS_OK = "ok"                    # 已入库，且本地文件与入库时一致
STATUS_CHANGED = "changed"          # 已入库，但本地 PDF 内容已变化，待更新
STATUS_NOT_INDEXED = "not_indexed"  # 本地有 PDF，尚未入库
STATUS_MISSING_PDF = "missing_pdf"  # 库中有文档，但本地 PDF 已不存在，更新时将移除
STATUS_MULTIPLE = "multiple_pdfs"   # 同一芯片存在多份 PDF，入库时以文件名排序靠后的为准


class DocManagerBusy(RuntimeError):
    """已有更新任务在执行。"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class DocTask:
    id: str
    kind: str  # sync
    label: str
    status: str = "running"  # running | done | failed
    started_at: str = ""
    finished_at: str = ""
    log: deque[str] = field(default_factory=lambda: deque(maxlen=400))
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self, log_tail: int = 80) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "label": self.label, "status": self.status,
                "started_at": self.started_at, "finished_at": self.finished_at, "error": self.error,
                "result": self.result, "log": list(self.log)[-log_tail:]}


def _failure_summary(result: dict[str, Any]) -> str:
    errs = [f"{p['chip_model']} 解析失败：{p['error']}" for p in result.get("parsed", []) if p.get("status") == "failed"]
    errs += [f"{d['path']} 同步失败：{d['error']}" for d in result.get("docs", []) if d.get("action") == "failed"]
    if not result.get("consistency", True):
        errs.append("PG 与 Qdrant 数量一致性校验未通过")
    return "；".join(errs) or "更新未成功，请查看日志"


class DocManager:
    def __init__(self, settings: Optional[Settings] = None, lock: Optional[asyncio.Lock] = None,
                 on_finished: Optional[Callable[[bool], Awaitable[None]]] = None) -> None:
        self.s = settings or get_settings()
        self.raw_dir = self.s.raw_pdf_dir
        self.lock = lock or asyncio.Lock()
        self.on_finished = on_finished
        self.tasks: dict[str, DocTask] = {}
        self._jobs: dict[str, asyncio.Task] = {}
        self._reserved = False  # 文件操作已开始、任务尚未拿到锁的短暂窗口
        self._sha_cache: dict[tuple[str, int, int], str] = {}

    # ---------------- 查询 ----------------
    def _local_pdfs(self) -> tuple[dict[str, list[Path]], list[str]]:
        """返回 (按芯片分组的 PDF, 文件名无法识别芯片型号的 PDF)。"""
        grouped: dict[str, list[Path]] = {}
        unrecognized: list[str] = []
        for p in sorted(self.raw_dir.glob("*.pdf")):
            chip = mx.chip_model_from_filename(p.name)
            if chip:
                grouped.setdefault(chip, []).append(p)
            else:
                unrecognized.append(p.name)
        return grouped, unrecognized

    def _sha(self, path: Path) -> str:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if key not in self._sha_cache:
            self._sha_cache = {k: v for k, v in self._sha_cache.items() if k[0] != str(path)}
            self._sha_cache[key] = _sha256(path)
        return self._sha_cache[key]

    async def list_documents(self) -> dict[str, Any]:
        async with pg.get_sessionmaker()() as session:
            docs = (await session.execute(select(pg.Document))).scalars().all()
            counts = dict((await session.execute(
                select(pg.ParentChunk.chip_model, func.count()).group_by(pg.ParentChunk.chip_model))).all())
        lib = {str(d.chip_model): d for d in docs}
        local, unrecognized = self._local_pdfs()
        rows = []
        for chip in sorted(set(lib) | set(local)):
            pdfs, doc = local.get(chip, []), lib.get(chip)
            if len(pdfs) > 1:
                status = STATUS_MULTIPLE
            elif pdfs and doc is None:
                status = STATUS_NOT_INDEXED
            elif not pdfs:
                status = STATUS_MISSING_PDF
            else:
                status = STATUS_OK if self._sha(pdfs[0]) == doc.pdf_sha256 else STATUS_CHANGED
            rows.append({
                "chip_model": chip, "doc_id": doc.doc_id if doc else mx.doc_id_for(chip),
                "status": status, "in_library": doc is not None, "pdfs": [p.name for p in pdfs],
                "parent_chunks": int(counts.get(chip, 0)),
                "updated_at": doc.updated_at.isoformat() if doc else None,
            })
        running = next((t for t in self.tasks.values() if t.status == "running"), None)
        return {"documents": rows, "unrecognized_pdfs": unrecognized, "busy": self.lock.locked() or self._reserved,
                "running_task": running.to_dict(log_tail=0) if running else None,
                "auth_required": bool(self.s.admin_token), "raw_pdf_dir": str(self.raw_dir)}

    # ---------------- 更新资料 ----------------
    def _ensure_idle(self) -> None:
        if self.lock.locked() or self._reserved:
            raise DocManagerBusy("已有文档更新任务在执行，请等待其完成后再试")

    async def _remove_missing_markdown(self, local_chips: set[str]) -> list[str]:
        """删除文件夹中已没有 PDF 的芯片所对应的 Markdown；返回将被移除的芯片型号。"""
        async with pg.get_sessionmaker()() as session:
            docs = (await session.execute(select(pg.Document))).scalars().all()
        removing = []
        for doc in docs:
            if str(doc.chip_model) in local_chips:
                continue
            md = (self.s.md_git_repo_dir / doc.md_file_path).resolve()
            if md.parent != self.s.md_git_repo_dir.resolve():
                raise ValueError(f"Markdown 路径异常，已中止更新：{doc.md_file_path}")
            if md.exists():
                md.unlink()  # 内容仍保留在 Markdown 仓库的 Git 历史中；放回 PDF 后可恢复
            removing.append(str(doc.chip_model))
        return removing

    async def sync_all(self) -> dict[str, Any]:
        """更新资料：以文件夹中的 PDF 为准，新增 / 更新文档，并移除文件夹中已不存在的芯片文档。"""
        self._ensure_idle()
        local, unrecognized = self._local_pdfs()
        if unrecognized:  # 无法识别型号的文件不能当作“不存在”，否则会误删库中文档
            raise ValueError("有 PDF 无法识别芯片型号，请先重命名（文件名需包含型号，如 esp32s3）："
                             + "、".join(unrecognized))
        removing = await self._remove_missing_markdown(set(local))
        task = await self.start("sync", "更新资料", [])
        return {"task": task.to_dict(log_tail=0), "removing": removing}

    # ---------------- 后台更新任务 ----------------
    async def start(self, kind: str, label: str, args: list[str]) -> DocTask:
        self._reserved = True
        task = DocTask(id=uuid.uuid4().hex[:12], kind=kind, label=label, started_at=_now())
        self.tasks[task.id] = task
        for tid, old in list(self.tasks.items()):  # 只保留最近若干个已结束的任务
            if len(self.tasks) <= MAX_TASKS:
                break
            if old.status != "running":
                del self.tasks[tid]
        self._jobs[task.id] = asyncio.create_task(self._execute(task, args))
        return task

    def get_task(self, task_id: str) -> Optional[DocTask]:
        return self.tasks.get(task_id)

    async def _execute(self, task: DocTask, args: list[str]) -> None:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        json_path = RESULT_DIR / f"{task.id}.json"
        before = await pg.registered_chip_models()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        cmd = [sys.executable, str(UPDATE_SCRIPT), *args, "--json-out", str(json_path)]
        proc: Optional[asyncio.subprocess.Process] = None
        try:
            async with self.lock:  # 与 /api/v1/admin/sync 互斥
                task.log.append("$ python scripts/run_etl_and_sync.py " + " ".join(args))
                proc = await asyncio.create_subprocess_exec(
                    *cmd, cwd=str(PROJECT_ROOT), env=env, stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
                assert proc.stdout is not None
                async for raw in proc.stdout:
                    task.log.append(raw.decode("utf-8", "replace").rstrip())
                code = await proc.wait()
            if json_path.exists():
                task.result = json.loads(json_path.read_text(encoding="utf-8"))
            if not task.result:
                task.status, task.error = "failed", f"更新进程异常退出（退出码 {code}），请查看日志"
            else:
                task.status = "done" if task.result.get("ok") else "failed"
                if task.status == "failed":
                    task.error = _failure_summary(task.result)
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                proc.kill()
            task.status, task.error = "failed", "服务关闭，更新任务被中止"
            raise
        except Exception as exc:  # noqa: BLE001
            task.status, task.error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            json_path.unlink(missing_ok=True)
            task.finished_at = _now()
            self._reserved = False
            self._jobs.pop(task.id, None)
            if self.on_finished:
                try:
                    chip_set_changed = set(before) != set(await pg.registered_chip_models())
                    await self.on_finished(chip_set_changed)
                except Exception:  # noqa: BLE001 - 缓存清理失败不影响更新结果
                    task.log.append("警告：更新后的问答缓存清理失败")

    async def shutdown(self) -> None:
        for job in list(self._jobs.values()):
            job.cancel()
        if self._jobs:
            await asyncio.gather(*self._jobs.values(), return_exceptions=True)
