"""块级增量同步自动化测试。

① 无修改重跑：
   a) Git 层：HEAD 未变化 → 同步直接返回（0 写入、0 Embedding）
   b) 块级：强制全量哈希比对 9 份文档 → 全部父块命中跳过（0 写入、0 Embedding）
② 模拟修改 esp32-s3_errata.md 中单条勘误 (ADC-183) 并 Git 提交 → 同步后仅该 1 个父块
   及其子块被重算：Embedding 文本数 == 该父块子块数，其余父块哈希 / 子块不变
③ git revert 还原测试修改并再次同步 → PG 指纹与 Qdrant 点数完全恢复到测试前

前置：已运行 scripts/run_etl_and_sync.py 完成首次入库。退出码 0 = 全部通过。
"""

from __future__ import annotations

import asyncio
import logging
import math
import sys
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from git import Actor  # noqa: E402
from qdrant_client import models  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.db import postgres as pg  # noqa: E402
from src.db import qdrant_client as qd  # noqa: E402
from src.ingestion.chunker import parse_markdown, split_child_chunks  # noqa: E402
from src.ingestion.docling_parser import PAGE_MARK_RE  # noqa: E402
from src.ingestion.git_ops_pipeline import GitOpsPipeline  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("test_incremental")

TARGET_FILE = "esp32-s3_errata.md"
TARGET_ERRATA = "ADC-183"
TEST_ACTOR = Actor("incremental-test", "test@esp32-rag.local")


class Checks:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, bool, str]] = []

    def add(self, case: str, name: str, ok: bool, detail: Any = "") -> bool:
        self.rows.append((case, name, bool(ok), str(detail)))
        return bool(ok)

    @property
    def ok(self) -> bool:
        return bool(self.rows) and all(r[2] for r in self.rows)

    def print(self) -> None:
        print("\n" + "=" * 100)
        print(" 块级增量同步测试报告")
        print("=" * 100)
        case = None
        for c, name, ok, detail in self.rows:
            if c != case:
                print(f"\n {c}")
                case = c
            print(f"   {'✅' if ok else '❌'} {name}  {detail}")
        print("\n" + "=" * 100)
        print(f" 结果: {'ALL PASSED' if self.ok else 'FAILED'}\n")


async def pg_snapshot() -> dict[str, str]:
    async with pg.get_sessionmaker()() as s:
        rows = (await s.execute(select(pg.ParentChunk.parent_id, pg.ParentChunk.chunk_hash))).all()
    return dict(rows)


async def sync_log_count() -> int:
    async with pg.get_sessionmaker()() as s:
        return (await s.execute(select(func.count()).select_from(pg.GitSyncLog))).scalar_one()


async def parent_content(parent_id: str) -> str:
    async with pg.get_sessionmaker()() as s:
        return (await s.execute(select(pg.ParentChunk.content)
                                .where(pg.ParentChunk.parent_id == parent_id))).scalar_one()


async def scroll_points(key: str, value: str) -> list[models.Record]:
    client, name = qd.get_qdrant_client(), get_settings().qdrant_children_collection
    flt = models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))])
    points, offset = [], None
    while True:
        batch, offset = await client.scroll(name, scroll_filter=flt, limit=256, offset=offset, with_payload=True)
        points.extend(batch)
        if offset is None:
            return points


async def qdrant_total() -> int:
    return await qd.count_points(get_settings().qdrant_children_collection)


def zero_write(report: Any) -> tuple[bool, str]:
    keys = ("added", "updated", "deleted", "meta_updated", "embedding_calls", "embedded_texts",
            "pg_rows_written", "qdrant_writes")
    totals = {k: report.total(k) for k in keys}
    return all(v == 0 for v in totals.values()), totals


def inject_marker(markdown: str, errata_id: str, marker: str) -> str:
    lines = markdown.split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## ") and f"[{errata_id}]" in ln)
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith(("# ", "## "))), len(lines))
    k = end - 1
    while k > start and (not lines[k].strip() or PAGE_MARK_RE.match(lines[k].strip())):
        k -= 1
    return "\n".join(lines[: k + 1] + ["", marker] + lines[k + 1:])


async def main() -> int:
    s = get_settings()
    checks = Checks()
    pipeline = GitOpsPipeline(s)
    repo = pipeline.repo
    test_sha = None
    reverted = False
    target_pid = f"{TARGET_FILE[:-3]}#{TARGET_ERRATA}"
    try:
        # ---------------- 前置条件 ----------------
        head, base = repo.head(), await pipeline.last_synced_commit()
        if not checks.add("前置条件", "Markdown 仓库已完成同步", head and base == head,
                          f"HEAD={str(head)[:10]} 已同步={str(base)[:10]}"):
            return 1
        if not checks.add("前置条件", "Markdown 工作区干净", not repo.repo.is_dirty(untracked_files=True)):
            return 1
        snap0, total0, logs0 = await pg_snapshot(), await qdrant_total(), await sync_log_count()
        checks.add("前置条件", "基线快照", True, f"PG 父块 {len(snap0)} | Qdrant 子块 {total0} | 同步日志 {logs0}")

        # ---------------- ① 无修改重跑 ----------------
        case = "① 无修改重跑同步"
        r = await pipeline.sync()
        ok, totals = zero_write(r)
        checks.add(case, "a) Git 层: HEAD 未变 → noop", r.mode == "noop" and not r.docs, f"mode={r.mode}")
        checks.add(case, "a) 0 写入 / 0 Embedding", ok and pipeline.embedder.stats.calls == 0, totals)

        r = await pipeline.sync(full_scan=True)
        ok, totals = zero_write(r)
        checks.add(case, "b) 块级: 全量哈希比对文档数", len(r.docs) == 9, f"{len(r.docs)} 份")
        checks.add(case, "b) 全部父块命中跳过", r.total("unchanged") == len(snap0),
                   f"跳过 {r.total('unchanged')}/{len(snap0)}")
        checks.add(case, "b) 0 写入 / 0 Embedding", ok and pipeline.embedder.stats.calls == 0, totals)
        checks.add(case, "b) PG / Qdrant / 同步日志均无变化",
                   await pg_snapshot() == snap0 and await qdrant_total() == total0
                   and await sync_log_count() == logs0 and r.log_id is None)

        # ---------------- ② 单条勘误修改 ----------------
        case = f"② 模拟修改单条勘误 {target_pid}"
        old_points = await scroll_points("parent_id", target_pid)
        md_path = s.md_git_repo_dir / TARGET_FILE
        original = md_path.read_text(encoding="utf-8")
        # 标记段落足够长，使该父块子块数增加；还原后多出的子块只能靠“按 parent_id 过滤删除”清除
        marker = (f"【增量测试 {uuid.uuid4().hex[:8]}】此段由 test_chunk_incremental.py 临时插入，"
                  f"用于验证块级增量同步，测试结束后自动还原。" + "模拟补充的规避措施说明：" * 30)
        md_path.write_text(inject_marker(original, TARGET_ERRATA, marker), encoding="utf-8", newline="\n")
        test_sha = repo.commit_all(f"test: 模拟修改单条勘误 {TARGET_ERRATA}", actor=TEST_ACTOR)
        checks.add(case, "Markdown 修改已提交 Git", bool(test_sha), (test_sha or "")[:10])

        new_parent = next(p for p in parse_markdown(repo.read_file(TARGET_FILE)).parents if p.parent_id == target_pid)
        expected_children = len(split_child_chunks(new_parent))
        calls0, texts0 = pipeline.embedder.stats.calls, pipeline.embedder.stats.texts

        r = await pipeline.sync()
        d = r.docs[0] if r.docs else None
        checks.add(case, "GitWatcher 仅定位到 1 个变更文件",
                   len(r.docs) == 1 and d.path == TARGET_FILE, [x.path for x in r.docs])
        checks.add(case, "块级 Diff: 仅 1 个父块修改",
                   d and (d.added, d.updated, d.deleted) == (0, 1, 0) and d.changed_parent_ids == [target_pid],
                   f"新增 {d.added} 修改 {d.updated} 删除 {d.deleted} 跳过 {d.unchanged} → {d.changed_parent_ids}" if d else "")
        emb_calls = pipeline.embedder.stats.calls - calls0
        emb_texts = pipeline.embedder.stats.texts - texts0
        checks.add(case, "Embedding 仅针对该父块的子块",
                   emb_texts == expected_children and emb_calls == math.ceil(expected_children / s.embedding_batch_size),
                   f"调用 {emb_calls} 次 / {emb_texts} 条（该父块子块 {expected_children} 个）")

        snap1 = await pg_snapshot()
        diff = sorted(k for k in snap0.keys() | snap1.keys() if snap0.get(k) != snap1.get(k))
        checks.add(case, "PG: 仅目标父块 chunk_hash 变化", diff == [target_pid], diff)
        checks.add(case, "PG: 父块内容包含测试标记", marker in await parent_content(target_pid))

        new_points = await scroll_points("parent_id", target_pid)
        checks.add(case, "Qdrant: 目标父块旧子块已按 parent_id 删除并重建",
                   len(new_points) == expected_children > len(old_points)
                   and all(p.payload["chunk_hash"] == snap1[target_pid] for p in new_points)
                   and any(marker in p.payload["text"] for p in new_points),
                   f"旧 {len(old_points)} → 新 {len(new_points)} 个子块")
        doc_points = await scroll_points("doc_id", TARGET_FILE[:-3])
        others_ok = all(p.payload["chunk_hash"] == snap0[p.payload["parent_id"]]
                        for p in doc_points if p.payload["parent_id"] != target_pid)
        total1 = await qdrant_total()
        checks.add(case, "Qdrant: 其余子块未被改写，总量守恒",
                   others_ok and total1 == total0 - len(old_points) + len(new_points), f"总子块 {total0} → {total1}")
        async with pg.get_sessionmaker()() as sess:
            last = (await sess.execute(select(pg.GitSyncLog).order_by(pg.GitSyncLog.id.desc()).limit(1))).scalar_one()
        checks.add(case, "git_sync_logs 审计记录",
                   last.commit_hash == test_sha and last.updated_chunks_count == 1 and last.modified_files == [TARGET_FILE],
                   f"id={last.id} updated={last.updated_chunks_count} files={last.modified_files}")

        # ---------------- ③ 还原 ----------------
        case = "③ 还原测试修改"
        revert_sha = repo.revert(test_sha)
        reverted = True
        r = await pipeline.sync()
        d = r.docs[0] if r.docs else None
        checks.add(case, "git revert 并同步: 仅该父块再次更新",
                   d and (d.added, d.updated, d.deleted) == (0, 1, 0), f"revert={revert_sha[:10]}")
        checks.add(case, "Markdown 文件已恢复原文", md_path.read_text(encoding="utf-8") == original)
        restored_points = await scroll_points("parent_id", target_pid)
        checks.add(case, "多出的子块已按 parent_id 删除",
                   len(restored_points) == len(old_points)
                   and all(p.payload["chunk_hash"] == snap0[target_pid] for p in restored_points),
                   f"{len(new_points)} → {len(restored_points)} 个子块")
        checks.add(case, "PG 指纹与 Qdrant 点数恢复到测试前",
                   await pg_snapshot() == snap0 and await qdrant_total() == total0,
                   f"父块 {len(snap0)} | 子块 {await qdrant_total()}")
    except Exception as exc:  # noqa: BLE001
        log.exception("测试执行异常")
        checks.add("异常", type(exc).__name__, False, exc)
    finally:
        if test_sha and not reverted:  # 断言失败 / 异常时也保证还原
            try:
                repo.revert(test_sha)
                await pipeline.sync()
                print(" 已自动 git revert 测试修改并重新同步")
            except Exception:  # noqa: BLE001
                log.exception("自动还原失败，请手动 git revert %s", test_sha)
        await pipeline.close()
        await pg.dispose_engine()
        await qd.close_qdrant_client()

    checks.print()
    return 0 if checks.ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
