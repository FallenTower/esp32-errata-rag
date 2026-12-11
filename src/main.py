"""FastAPI 入口：问答 / 检索调试 / 运维管理端点。

问答
  POST /api/v1/ask/stream   SSE 流式问答（event: meta | retrieval | delta | done | error）
  POST /api/v1/ask          非流式问答（聚合结果）
  POST /api/v1/retrieve     仅检索 + 精排（不调用 LLM），用于排查召回质量
运维（配置 ADMIN_TOKEN 后需携带请求头 X-Admin-Token）
  GET    /api/v1/admin/stats       文档 / 父块 / 子块 / 缓存统计
  GET    /api/v1/admin/sync-logs   Git 同步审计日志
  POST   /api/v1/admin/sync        触发块级 GitOps 增量同步（Markdown 仓库 → PG / Qdrant）
  DELETE /api/v1/admin/cache       清理语义缓存（全部 / 指定芯片 / 仅 L1）
文档管理（聊天页“文档管理”面板使用，同样受 ADMIN_TOKEN 保护；新型号无需改代码或重启）
  GET    /api/v1/admin/documents                文档列表 + 本地 PDF 与库的一致性状态
  GET    /api/v1/admin/documents/check          上传前预检查（文件名 → 芯片型号）
  POST   /api/v1/admin/documents                上传 PDF（请求体为文件内容），后台入库 / 更新
  POST   /api/v1/admin/documents/sync           对账并修复：解析有变化的本地 PDF 并同步
  DELETE /api/v1/admin/documents/{doc_id}       删除文档（PDF 移入 .trash，并从库中移除）
  GET    /api/v1/admin/documents/tasks/{task}   后台更新任务的进度与结果
健康检查
  GET /health
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from src.config import get_settings
from src.db import postgres as pg
from src.db import qdrant_client as qd
from src.doc_manager import MAX_UPLOAD_BYTES, DocManager, DocManagerBusy
from src.retrieval.qa_service import QAEvent, QAService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
for _noisy in ("httpx", "openai"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("rag-api")


# =============================================================================
# 生命周期
# =============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = get_settings()
    await pg.check_postgres_connection()
    await qd.check_qdrant_connection()
    app.state.qa = QAService(s)
    app.state.sync_lock = asyncio.Lock()

    async def _docs_changed(chip_set_changed: bool) -> None:
        """文档更新完成后清理问答缓存：已登记型号有增减时，“所有芯片”类旧答案全部作废。"""
        if chip_set_changed:
            await app.state.qa.cache.clear()
        else:
            app.state.qa.cache.invalidate_l1()

    # 文档管理与 /admin/sync 共用同一把锁，避免两个进程同时写库
    app.state.docs = DocManager(s, lock=app.state.sync_lock, on_finished=_docs_changed)
    log.info("RAG API 已启动 | chat=%s embedding=%s rerank=%s", s.chat_model, s.embedding_model, s.rerank_model)
    try:
        yield
    finally:
        await app.state.docs.shutdown()
        await app.state.qa.close()
        await pg.dispose_engine()
        await qd.close_qdrant_client()


app = FastAPI(
    title="ESP32 全系列芯片勘误表 RAG",
    description="芯片型号硬隔离 + Dense/BM25 混合召回 + RRF + Cross-Encoder 精排 + 双校验语义缓存",
    version="0.3.0",
    lifespan=lifespan,
)

# 干净聊天页：静态资源随镜像/源码提供，不依赖 CDN
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@app.get("/", include_in_schema=False)
async def ui_redirect() -> RedirectResponse:
    """根路径直接进聊天页，避免 404。"""
    return RedirectResponse(url="/ui/")


app.mount("/ui", StaticFiles(directory=WEB_DIR, html=True), name="ui")


def get_qa(request: Request) -> QAService:
    return request.app.state.qa


def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    token = get_settings().admin_token
    expected = token.get_secret_value() if token else ""
    if expected and not (x_admin_token and secrets.compare_digest(x_admin_token, expected)):
        raise HTTPException(status_code=401, detail="无效的 X-Admin-Token")


# =============================================================================
# 请求 / 响应模型
# =============================================================================
class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500, description="排障问题")
    chip_models: Optional[list[str]] = Field(
        default=None, description="显式指定目标芯片（如 ESP32-S3）；为空则自动识别。未登记的型号返回 422")
    use_cache: bool = Field(default=True, description="是否启用双校验语义缓存")
    debug: bool = Field(default=True, description="SSE 是否输出 meta/retrieval 调试事件；干净 UI 显式传 false")


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    chip_models: Optional[list[str]] = None
    with_text: bool = False


class SyncRequest(BaseModel):
    full_scan: bool = Field(default=False, description="忽略 Git diff，对全部文档做块级哈希比对")


def _chips(req_chips: Optional[list[str]]) -> Optional[list[str]]:
    return [c.strip().upper() for c in req_chips] if req_chips else None


async def _check_chips(qa: QAService, chips: Optional[list[str]]) -> None:
    """按文档表核对显式指定的型号；未登记的型号以 422 返回（而不是流式中途报错）。"""
    try:
        await qa.analyzer.refresh()
        qa.analyzer.check_known(chips)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _sse(ev: QAEvent) -> str:
    return f"event: {ev.type}\ndata: {json.dumps(ev.data, ensure_ascii=False, default=str)}\n\n"


# =============================================================================
# 问答
# =============================================================================
@app.post("/api/v1/ask/stream", tags=["问答"], summary="SSE 流式问答")
async def ask_stream(req: AskRequest, qa: QAService = Depends(get_qa)) -> StreamingResponse:
    chips = _chips(req.chip_models)
    await _check_chips(qa, chips)

    async def gen() -> AsyncIterator[str]:
        try:
            async for ev in qa.ask_stream(req.question, chips, req.use_cache, req.debug):
                yield _sse(ev)
        except asyncio.CancelledError:  # 客户端断开
            log.info("客户端断开，终止生成")
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("流式问答失败")
            yield _sse(QAEvent("error", {"error": type(exc).__name__, "message": str(exc)}))

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/v1/ask", tags=["问答"], summary="非流式问答")
async def ask(req: AskRequest, qa: QAService = Depends(get_qa)) -> dict[str, Any]:
    try:
        return await qa.ask(req.question, _chips(req.chip_models), req.use_cache)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/retrieve", tags=["问答"], summary="仅检索与精排（不调用 LLM）")
async def retrieve(req: RetrieveRequest, qa: QAService = Depends(get_qa)) -> dict[str, Any]:
    chips = _chips(req.chip_models)
    await _check_chips(qa, chips)
    try:
        analysis = qa.analyzer.analyze(req.question, chips)
    except ValueError as exc:  # 问题文本中出现未登记的型号
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    outcome = await qa.retrieve(analysis)
    s = get_settings()
    return {"query_analysis": analysis.to_dict(), **outcome.to_dict(with_text=req.with_text),
            "passes_gate": outcome.top_score is not None and outcome.top_score >= s.confidence_threshold,
            "threshold": s.confidence_threshold}


# =============================================================================
# 健康检查 / 运维
# =============================================================================
@app.get("/health", tags=["运维"])
async def health() -> dict[str, Any]:
    s = get_settings()
    status: dict[str, Any] = {"status": "ok"}
    try:
        status["postgres"] = (await pg.check_postgres_connection()).split(",")[0]
    except Exception as exc:  # noqa: BLE001
        status.update(status="degraded", postgres=f"error: {exc}")
    try:
        status["qdrant"] = await qd.check_qdrant_connection()
        status["children_points"] = await qd.count_points(s.qdrant_children_collection)
    except Exception as exc:  # noqa: BLE001
        status.update(status="degraded", qdrant=f"error: {exc}")
    if status["status"] != "ok":
        raise HTTPException(status_code=503, detail=status)
    return status


@app.get("/api/v1/admin/stats", tags=["运维"], dependencies=[Depends(require_admin)])
async def admin_stats() -> dict[str, Any]:
    s = get_settings()
    async with pg.get_sessionmaker()() as session:
        docs = (await session.execute(select(func.count()).select_from(pg.Document))).scalar_one()
        per_chip = dict((await session.execute(
            select(pg.ParentChunk.chip_model, func.count()).group_by(pg.ParentChunk.chip_model))).all())
        last = (await session.execute(
            select(pg.GitSyncLog).order_by(pg.GitSyncLog.id.desc()).limit(1))).scalar_one_or_none()
    qa: QAService = app.state.qa
    return {
        "documents": docs,
        "parent_chunks": sum(per_chip.values()),
        "parent_chunks_per_chip": dict(sorted(per_chip.items())),
        "children_points": await qd.count_points(s.qdrant_children_collection),
        "cache": {"l2_entries": await qa.cache.count(), "l1_entries": len(qa.cache.l1)},
        "last_sync": None if last is None else {
            "id": last.id, "commit": last.commit_hash, "synced_at": last.synced_at.isoformat()},
        "models": {"chat": s.chat_model, "embedding": s.embedding_model, "rerank": s.rerank_model},
    }


@app.get("/api/v1/admin/sync-logs", tags=["运维"], dependencies=[Depends(require_admin)])
async def admin_sync_logs(limit: int = Query(default=20, ge=1, le=200)) -> list[dict[str, Any]]:
    async with pg.get_sessionmaker()() as session:
        rows = (await session.execute(
            select(pg.GitSyncLog).order_by(pg.GitSyncLog.id.desc()).limit(limit))).scalars().all()
    return [{"id": r.id, "commit": r.commit_hash, "modified_files": r.modified_files,
             "added": r.added_chunks_count, "updated": r.updated_chunks_count,
             "deleted": r.deleted_chunks_count, "synced_at": r.synced_at.isoformat()} for r in rows]


@app.post("/api/v1/admin/sync", tags=["运维"], dependencies=[Depends(require_admin)])
async def admin_sync(req: SyncRequest) -> dict[str, Any]:
    from src.ingestion.git_ops_pipeline import GitOpsPipeline  # 延迟导入：仅运维时需要

    qa: QAService = app.state.qa
    if app.state.sync_lock.locked():
        raise HTTPException(status_code=409, detail="已有同步任务在执行")
    async with app.state.sync_lock:
        pipeline = GitOpsPipeline(get_settings(), embedder=qa.embedder, sparse=qa.sparse)  # 复用连接，不关闭
        report = await pipeline.sync(full_scan=req.full_scan)
    changed_chips = sorted({d.chip_model for d in report.docs if d.changed_parent_ids or d.action == "removed"})
    if changed_chips:  # Qdrant query_cache 已由管线按芯片清理，这里同步清理本进程 L1
        qa.cache.invalidate_l1(changed_chips)
    return {
        "mode": report.mode, "head": report.head, "base": report.base, "log_id": report.log_id, "ok": report.ok,
        "added": report.total("added"), "updated": report.total("updated"), "deleted": report.total("deleted"),
        "embedding_calls": report.total("embedding_calls"), "cache_invalidated_chips": changed_chips,
        "docs": [{"doc_id": d.doc_id, "action": d.action, "added": d.added, "updated": d.updated,
                  "deleted": d.deleted, "error": d.error} for d in report.docs],
    }


@app.delete("/api/v1/admin/cache", tags=["运维"], dependencies=[Depends(require_admin)])
async def admin_clear_cache(
    chip_model: Optional[list[str]] = Query(default=None),
    level: Literal["all", "l1"] = Query(default="all"),
) -> dict[str, Any]:
    qa: QAService = app.state.qa
    chips = [c.strip().upper() for c in chip_model] if chip_model else None
    if level == "l1":
        return {"level": "l1", "l1_cleared": qa.cache.invalidate_l1(chips)}
    cleared = await qa.cache.clear(chips)
    return {"level": "all", "chips": chips or "ALL", "l1_cleared": cleared, "l2_remaining": await qa.cache.count()}


# =============================================================================
# 文档管理
# =============================================================================
_DOCS_ADMIN = [Depends(require_admin)]


def get_docs(request: Request) -> DocManager:
    return request.app.state.docs


def _doc_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, DocManagerBusy):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))  # ValueError：文件名 / 内容不合法


@app.get("/api/v1/admin/documents", tags=["文档管理"], summary="文档列表与本地 PDF 一致性", dependencies=_DOCS_ADMIN)
async def list_documents(docs: DocManager = Depends(get_docs)) -> dict[str, Any]:
    return await docs.list_documents()


@app.get("/api/v1/admin/documents/check", tags=["文档管理"], summary="上传前预检查", dependencies=_DOCS_ADMIN)
async def check_document(filename: str = Query(min_length=1, max_length=255),
                         docs: DocManager = Depends(get_docs)) -> dict[str, Any]:
    try:
        return await docs.check_filename(filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/admin/documents", status_code=202, tags=["文档管理"],
          summary="上传 PDF（请求体为文件内容）并在后台入库 / 更新", dependencies=_DOCS_ADMIN)
async def upload_document(request: Request, filename: str = Query(min_length=1, max_length=255),
                          docs: DocManager = Depends(get_docs)) -> dict[str, Any]:
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 上限")
    try:
        return await docs.upload(filename, await request.body())
    except (DocManagerBusy, FileNotFoundError, ValueError) as exc:
        raise _doc_http_error(exc) from exc


@app.post("/api/v1/admin/documents/sync", status_code=202, tags=["文档管理"],
          summary="对账并修复：解析有变化的本地 PDF 并同步（只新增 / 更新，不删除)", dependencies=_DOCS_ADMIN)
async def sync_documents(docs: DocManager = Depends(get_docs)) -> dict[str, Any]:
    try:
        return await docs.sync_all()
    except DocManagerBusy as exc:
        raise _doc_http_error(exc) from exc


@app.delete("/api/v1/admin/documents/{doc_id}", status_code=202, tags=["文档管理"],
            summary="删除文档：PDF 移入 .trash，并从库中移除", dependencies=_DOCS_ADMIN)
async def remove_document(doc_id: str, docs: DocManager = Depends(get_docs)) -> dict[str, Any]:
    try:
        return await docs.remove(doc_id)
    except (DocManagerBusy, FileNotFoundError, ValueError) as exc:
        raise _doc_http_error(exc) from exc


@app.get("/api/v1/admin/documents/tasks/{task_id}", tags=["文档管理"],
          summary="后台更新任务的进度与结果", dependencies=_DOCS_ADMIN)
async def document_task(task_id: str, docs: DocManager = Depends(get_docs)) -> dict[str, Any]:
    task = docs.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在（服务可能已重启），请刷新文档列表查看结果")
    return task.to_dict()
