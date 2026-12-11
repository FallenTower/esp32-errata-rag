"""ETL + 块级 GitOps 同步：PDF → Docling Markdown → Git 提交 → 块级增量入库。

用法（项目根目录下）：
    python scripts/run_etl_and_sync.py                 # 解析（PDF 未变化则跳过）+ 提交 + 增量同步
    python scripts/run_etl_and_sync.py --force-parse   # 强制重新渲染全部 Markdown
    python scripts/run_etl_and_sync.py --force-parse --no-cache   # 连 Docling 模型推理一起重跑
    python scripts/run_etl_and_sync.py --skip-parse    # 只做 Git 增量同步
    python scripts/run_etl_and_sync.py --full-scan     # 忽略 Git diff，对全部文档做块级哈希比对
    python scripts/run_etl_and_sync.py --only ESP32-S3 ESP32-C3
    python scripts/run_etl_and_sync.py --json-out .cache/update.json   # 另存机器可读结果（页面文档管理使用）

单份 PDF 解析失败（文件损坏 / 文件名无法识别型号）不会中断其他文档：该文档记为 failed、
库中保留其旧版本，脚本最终以非 0 退出码提示。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.docling_parser import DoclingParser, ParseResult  # noqa: E402  (须最先导入：设置 HF_ENDPOINT)

from qdrant_client import models  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.db import postgres as pg  # noqa: E402
from src.db import qdrant_client as qd  # noqa: E402
from src.ingestion.git_ops_pipeline import GitOpsPipeline, MarkdownGitRepo, SyncReport  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
for noisy in ("httpx", "openai", "docling", "docling_core", "RapidOCR", "transformers"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("etl")


def print_report(parsed: dict[str, ParseResult], report: SyncReport, emb_tokens: int) -> None:
    print("\n" + "=" * 118)
    print(f" 同步模式: {report.mode} | 基线 {(report.base or '-')[:10]} → HEAD {(report.head or '-')[:10]}"
          f" | git_sync_logs.id={report.log_id}")
    print("=" * 118)
    hdr = (f" {'doc_id':<18}{'芯片':<11}{'页数':>4}{'解析(s)':>9}{'父块':>6}{'子块':>6}"
           f"{'新增':>6}{'修改':>6}{'删除':>6}{'跳过':>6}{'Emb调用':>8}{'Emb文本':>8}{'同步(s)':>9}  状态")
    print(hdr)
    print("-" * 118)
    by_doc = {d.doc_id: d for d in report.docs}
    for doc_id in sorted(set(by_doc) | set(parsed)):
        p, d = parsed.get(doc_id), by_doc.get(doc_id)
        print(f" {doc_id:<18}{(d.chip_model if d else p.chip_model):<11}"
              f"{(p.pages if p else 0):>4}{(f'{p.seconds:.1f}' if p else '-'):>9}"
              f"{(d.parents_total if d else 0):>6}{(d.children_total if d else 0):>6}"
              f"{(d.added if d else 0):>6}{(d.updated if d else 0):>6}{(d.deleted if d else 0):>6}"
              f"{(d.unchanged if d else 0):>6}{(d.embedding_calls if d else 0):>8}{(d.embedded_texts if d else 0):>8}"
              f"{(f'{d.seconds:.1f}' if d else '-'):>9}  "
              f"{(p.status if p else '-')}/"
              f"{(d.action if d else ('noop(已同步)' if report.mode == 'noop' else 'not-synced'))}"
              f"{(' ' + (d.error if d and d.error else (p.error if p else ''))) if (d and d.error) or (p and p.error) else ''}")
    print("-" * 118)
    print(f" 合计: 父块 {report.total('parents_total')} | 子块 {report.total('children_total')} | "
          f"新增 {report.total('added')} 修改 {report.total('updated')} 删除 {report.total('deleted')} "
          f"跳过 {report.total('unchanged')} | Embedding 调用 {report.total('embedding_calls')} 次 / "
          f"{report.total('embedded_texts')} 条 / {emb_tokens} tokens | 同步耗时 {report.seconds:.1f}s")


async def consistency_check(report: SyncReport) -> bool:
    """PG 父块总数 / Qdrant 子块总数 与 Markdown 期望值逐文档核对。"""
    s = get_settings()
    ok = True
    async with pg.get_sessionmaker()() as session:
        rows = (await session.execute(
            select(pg.ParentChunk.doc_id, func.count()).group_by(pg.ParentChunk.doc_id))).all()
    pg_counts = dict(rows)
    for d in report.docs:
        if d.action == "failed":
            continue
        q = await qd.count_points(s.qdrant_children_collection, models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=d.doc_id))]))
        pg_n = pg_counts.get(d.doc_id, 0)
        if pg_n != d.parents_total or q != d.children_total:
            ok = False
            log.error("一致性校验失败 %s: PG 父块 %d/%d, Qdrant 子块 %d/%d",
                      d.doc_id, pg_n, d.parents_total, q, d.children_total)
    total_q = await qd.count_points(s.qdrant_children_collection)
    print(f" 一致性校验: {'通过' if ok else '失败'} | PG parent_chunks 总数 {sum(pg_counts.values())}"
          f" | Qdrant errata_children 总数 {total_q}")
    return ok


def write_json(path: Path, parsed: dict[str, ParseResult], report: SyncReport, consistency: bool) -> None:
    """机器可读的更新结果，供页面文档管理展示。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "ok": report.ok and consistency and not any(r.status == "failed" for r in parsed.values()),
        "mode": report.mode, "head": report.head, "base": report.base, "log_id": report.log_id,
        "consistency": consistency, "seconds": round(report.seconds, 1),
        "parsed": [{"doc_id": r.doc_id, "chip_model": r.chip_model, "pdf": r.pdf_path.name, "status": r.status,
                    "pages": r.pages, "error": r.error} for r in parsed.values()],
        "docs": [{"doc_id": d.doc_id, "chip_model": d.chip_model, "path": d.path, "action": d.action,
                  "parents_total": d.parents_total, "children_total": d.children_total,
                  "added": d.added, "updated": d.updated, "deleted": d.deleted, "unchanged": d.unchanged,
                  "embedding_calls": d.embedding_calls, "error": d.error} for d in report.docs],
        "totals": {"added": report.total("added"), "updated": report.total("updated"),
                   "deleted": report.total("deleted"), "unchanged": report.total("unchanged"),
                   "embedding_calls": report.total("embedding_calls")},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


async def main(args: argparse.Namespace) -> int:
    s = get_settings()
    only = set(args.only) if args.only else None
    parsed: dict[str, ParseResult] = {}

    # ---- 1. PDF → Markdown ----
    if not args.skip_parse:
        t0 = time.perf_counter()
        log.info("阶段 1/3: Docling 解析 %s（HF_ENDPOINT=%s）", s.raw_pdf_dir, s.hf_endpoint)
        try:
            for r in DoclingParser(s, use_cache=not args.no_cache).parse_all(only=only, force=args.force_parse):
                parsed[r.doc_id] = r
        except FileNotFoundError:  # 目录为空（例如最后一份文档已通过页面删除）：仍继续同步以移除库中文档
            log.warning("%s 下没有 PDF，跳过解析阶段", s.raw_pdf_dir)
        n_failed = sum(r.status == "failed" for r in parsed.values())
        if n_failed:
            log.error("%d 份文档解析失败（库中保留其旧版本），详见下方报告", n_failed)
        log.info("解析阶段完成，耗时 %.1fs", time.perf_counter() - t0)

    # ---- 2. Git 提交固化文本基线 ----
    repo = MarkdownGitRepo(s.md_git_repo_dir)
    n_parsed = sum(r.status in ("parsed", "cached") for r in parsed.values())
    sha = repo.commit_all(f"etl: docling 解析 {n_parsed} 份勘误表" if n_parsed else "etl: sync markdown")
    log.info("阶段 2/3: Markdown 仓库提交 %s", sha[:10] if sha else "（无变更）")

    # ---- 3. 块级增量同步 ----
    log.info("阶段 3/3: 块级增量同步%s", "（全量哈希比对）" if args.full_scan else "")
    pipeline = GitOpsPipeline(s)
    try:
        report = await pipeline.sync(full_scan=args.full_scan)
        print_report(parsed, report, pipeline.embedder.stats.tokens)
        consistency = await consistency_check(report)
        ok = report.ok and consistency and not any(r.status == "failed" for r in parsed.values())
        if args.json_out:
            write_json(Path(args.json_out), parsed, report, consistency)
    finally:
        await pipeline.close()
        await pg.dispose_engine()
        await qd.close_qdrant_client()
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PDF → Markdown → Git → 块级增量入库")
    ap.add_argument("--force-parse", action="store_true", help="强制重新渲染全部 Markdown")
    ap.add_argument("--no-cache", action="store_true", help="不使用 Docling 解析缓存，重新运行版面 / 表格模型")
    ap.add_argument("--skip-parse", action="store_true", help="跳过 PDF 解析，仅同步 Git 仓库")
    ap.add_argument("--full-scan", action="store_true", help="忽略 Git diff，对全部文档做块级哈希比对")
    ap.add_argument("--only", nargs="*", help="仅解析指定芯片型号，如 ESP32-S3")
    ap.add_argument("--json-out", default=None, help="把更新结果另存为 JSON 文件")
    sys.exit(asyncio.run(main(ap.parse_args())))
