"""四组消融实验评测：Baseline 0 / Exp 1 / Exp 2 / Exp 3 → data/eval/ablation_report.md

纪律与保护
----------
- 全过程禁用两级语义缓存：Exp 3 显式 use_cache=False（命中即报错），Exp 1/2 不经过缓存层；
  评测前后核对 query_cache 条目数并写入报告。
- 并发：asyncio.Semaphore(6)，每题“系统作答 → LLM 裁判打分”为一个任务。
- 断点续跑：每题完成即追加写入 .cache/eval/ablation/<指纹>/<system>.jsonl；每个实验组跑完立即落盘
  <system>.summary.json。指纹 = 数据集内容 + 关键配置，任一变化自动使用新目录。
- 结束后清理临时集合 eval_naive_temp（--keep-naive-index 可保留）。

用法：
    python scripts/run_ablation_eval.py                      # 全部 4 组（自动续跑）
    python scripts/run_ablation_eval.py --systems exp1 exp3  # 指定实验组
    python scripts/run_ablation_eval.py --report-only        # 仅用已落盘结果生成报告
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import func, select  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.db import postgres as pg  # noqa: E402
from src.db import qdrant_client as qd  # noqa: E402
from src.evaluation.dataset import load_dataset  # noqa: E402
from src.evaluation.judge import gate_refusal_result, judge  # noqa: E402
from src.evaluation.llm import LLMClient  # noqa: E402
from src.evaluation.metrics import hit_and_rr, pollution_rate, summarize_system  # noqa: E402
from src.evaluation.report import render_report  # noqa: E402
from src.evaluation.systems import (  # noqa: E402
    NAIVE_COLLECTION, SYSTEM_LABELS, ClosedBookSystem, FullSystem, HybridNoFilterSystem, NaiveRAGSystem,
)
from src.ingestion.git_ops_pipeline import MarkdownGitRepo  # noqa: E402
from src.retrieval.qa_service import QAService  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
for _n in ("httpx", "httpx2", "openai", "src.retrieval.reranker"):
    logging.getLogger(_n).setLevel(logging.WARNING)
log = logging.getLogger("ablation")

DATASET = ROOT / "data" / "eval" / "golden_qa.json"
REPORT = ROOT / "data" / "eval" / "ablation_report.md"
RESULTS = ROOT / "data" / "eval" / "ablation_results.json"
CKPT_ROOT = ROOT / ".cache" / "eval" / "ablation"
ORDER = ("baseline0", "exp1", "exp2", "exp3")


def fingerprint(dataset_bytes: bytes) -> str:
    s = get_settings()
    cfg = {k: getattr(s, k) for k in ("chat_model", "embedding_model", "rerank_model", "embedding_dim", "dense_top_k",
                                      "sparse_top_k", "rrf_k", "rrf_top_n", "rerank_top_n", "confidence_threshold",
                                      "context_min_score", "chat_temperature")}
    return hashlib.sha256(dataset_bytes + json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    rows[r["qid"]] = r
    return rows


async def run_one(system: Any, item: dict[str, Any], judge_llm: LLMClient) -> dict[str, Any]:
    answerable = item["category"] != "unanswerable_rejection"
    has_retrieval = system.name != "baseline0"
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            out = await system.run(item)
            jr = gate_refusal_result(item) if out.refused_by_gate else await judge(judge_llm, item, out.answer, out.contexts)
            parents = [u.parent_id for u in out.retrieved]
            chips = [u.chip_model for u in out.retrieved]
            hit, rr = hit_and_rr(parents, item["expected_parent_ids"]) if (answerable and has_retrieval) else (None, None)
            return {
                "qid": item["id"], "system": system.name, "category": item["category"], "question": item["question"],
                "target_chips": item["target_chips"], "answer": out.answer, "retrieved": [asdict(u) for u in out.retrieved],
                "retrieved_chips": chips, "hit": hit, "rr": rr,
                "pollution": pollution_rate(chips, item["target_chips"]) if has_retrieval else None,
                "faithfulness": jr.faithfulness, "accuracy": jr.accuracy, "is_refusal": jr.is_refusal,
                "judge": jr.to_dict(), "latency_ms": round(out.latency_ms, 1),
                "retrieval_ms": round(out.retrieval_ms, 1) if out.retrieval_ms is not None else None,
                "refused_by_gate": out.refused_by_gate, "extra": out.extra, "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - 网络抖动：退避重试
            last_exc = exc
            await asyncio.sleep(3 * (attempt + 1))
    return {"qid": item["id"], "system": system.name, "error": f"{type(last_exc).__name__}: {last_exc}"}


class CircuitOpen(RuntimeError):
    """连续失败触发熔断：上游 API 不可用（如 403/限流/断网），停止空跑，等待恢复后断点续跑。"""


async def run_system(name: str, system: Any, items: list[dict], ckpt: Path, judge_llm: LLMClient,
                     concurrency: int, breaker: int) -> dict[str, dict[str, Any]]:
    path = ckpt / f"{name}.jsonl"
    rows = load_rows(path)
    todo = [it for it in items if it["id"] not in rows]
    log.info("▶ %s：已完成 %d / %d，待跑 %d", SYSTEM_LABELS[name], len(rows), len(items), len(todo))
    if todo:
        await system.setup()
        sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
        done, errors, streak, t0 = 0, 0, 0, time.perf_counter()
        tripped = asyncio.Event()
        last_error = ""

        async def task(it: dict[str, Any]) -> None:
            nonlocal done, errors, streak, last_error
            async with sem:
                if tripped.is_set():  # 已熔断：不再发起请求、不落盘，留待续跑
                    return
                row = await run_one(system, it, judge_llm)
            async with lock:  # 逐题落盘
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if row.get("error"):
                    errors += 1
                    streak += 1
                    last_error = row["error"]
                    log.warning("  %s %s 失败：%s", name, it["id"], row["error"][:160])
                    if streak >= breaker and not tripped.is_set():
                        tripped.set()
                        log.error("  %s 连续 %d 题失败，触发熔断，停止发起新请求", name, streak)
                else:
                    streak = 0
                    rows[row["qid"]] = row
                done += 1
                if done % 20 == 0 or done == len(todo):
                    log.info("  %s 进度 %d/%d（失败 %d，%.0fs）", name, done, len(todo), errors, time.perf_counter() - t0)

        await asyncio.gather(*(task(it) for it in todo))
        if tripped.is_set():
            raise CircuitOpen(f"{name} 已完成 {len(rows)}/{len(items)}；最近错误：{last_error[:200]}")
    return rows


def environment(s: Any, extra: dict[str, Any]) -> dict[str, Any]:
    def git(*a: str) -> str:
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
        except Exception:  # noqa: BLE001
            return "-"

    return {
        "运行时间": time.strftime("%Y-%m-%d %H:%M:%S"),
        "平台": f"{platform.platform()} · Python {platform.python_version()} · {os.cpu_count()} 逻辑核 CPU（无 GPU）",
        "生成模型 CHAT_MODEL": f"`{s.chat_model}`（temperature={s.chat_temperature}）",
        "向量模型 EMBEDDING_MODEL": f"`{s.embedding_model}`（{s.embedding_dim} 维）",
        "精排模型 RERANK_MODEL": f"`{s.rerank_model}`",
        "裁判模型": f"`{s.chat_model}`（LLM-as-a-Judge，temperature=0，Ragas 准则）",
        "存储": f"{extra['pg_version']} · Qdrant {extra['qdrant_version']}",
        "索引规模": f"父块 {extra['n_parents']} · 子块 {extra['n_children']} · Naive 定长块 {extra.get('naive_chunks', '—')}",
        "检索参数": f"Dense/BM25 Top-{s.dense_top_k}/{s.sparse_top_k} · RRF k={s.rrf_k} Top-{s.rrf_top_n} · "
                    f"精排 Top-{s.rerank_top_n} · 拒答阈值 {s.confidence_threshold}",
        "并发": f"asyncio.Semaphore({extra['concurrency']})",
        "代码版本": f"主仓库 {git('rev-parse', '--short', 'HEAD')}"
                    f"{'（含未提交的工作区改动）' if git('status', '--porcelain', '--untracked-files=no') not in ('', '-') else ''}"
                    f" · Markdown 仓库 {extra['md_head'][:7]}",
        "评测耗时 / 调用量": extra.get("usage", "—"),
    }


async def main(args: argparse.Namespace) -> int:
    s = get_settings()
    raw = DATASET.read_bytes()
    data = load_dataset(DATASET)
    items = data["items"]
    if args.limit:  # 冒烟测试：每个题型各取前 N 题
        seen: dict[str, int] = {}
        items = [it for it in items if (seen.__setitem__(it["category"], seen.get(it["category"], 0) + 1)
                                        or seen[it["category"]] <= args.limit)]
    fp = fingerprint(raw) + (f"-limit{args.limit}" if args.limit else "")
    ckpt = CKPT_ROOT / fp
    ckpt.mkdir(parents=True, exist_ok=True)
    log.info("数据集 %d 题 | 检查点目录 %s", len(items), ckpt.relative_to(ROOT))

    t_start = time.perf_counter()
    cache_before = await qd.count_points(s.qdrant_cache_collection)
    judge_llm, gen_llm = LLMClient(s, concurrency=args.concurrency), LLMClient(s, concurrency=None)
    qa = QAService(s)
    naive = NaiveRAGSystem(gen_llm, qa.embedder, s, keep_index=args.keep_naive_index)
    systems = {"baseline0": ClosedBookSystem(gen_llm), "exp1": naive, "exp2": HybridNoFilterSystem(qa), "exp3": FullSystem(qa)}
    all_rows: dict[str, dict[str, dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    circuit_open = False
    ids = {it["id"] for it in items}
    before = {n: sum(1 for k in load_rows(ckpt / f"{n}.jsonl") if k in ids) for n in ORDER}
    session_started = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        for name in ORDER:
            if args.report_only or name not in args.systems or circuit_open:
                rows = load_rows(ckpt / f"{name}.jsonl")
            else:
                try:
                    rows = await run_system(name, systems[name], items, ckpt, judge_llm, args.concurrency, args.breaker)
                except CircuitOpen as exc:
                    log.error("⛔ 熔断：%s —— 后续实验组本次不再运行，API 恢复后重新执行本脚本即可断点续跑", exc)
                    circuit_open = True
                    rows = load_rows(ckpt / f"{name}.jsonl")
            rows = {k: v for k, v in rows.items() if k in {it["id"] for it in items}}
            all_rows[name] = rows
            if len(rows) == len(items):
                summaries[name] = summarize_system(list(rows.values()), has_retrieval=name != "baseline0")
                if name == "exp1":  # 续跑未触发 setup 时，按同一切分规则本地重算块数（不调用模型）
                    summaries[name]["naive_chunks"] = naive.n_chunks or len(naive.build_chunks())
                (ckpt / f"{name}.summary.json").write_text(  # 每组跑完立即落盘
                    json.dumps(summaries[name], ensure_ascii=False, indent=2), encoding="utf-8")
                log.info("■ %s 完成：Acc=%.3f %s", SYSTEM_LABELS[name], summaries[name]["answer_accuracy"] or 0,
                         f"Hit@5={summaries[name].get('hit_rate_at_5', 0) or 0:.3f}" if name != "baseline0" else "")
        if not args.report_only and not circuit_open:  # 熔断时保留临时索引，续跑免重建
            await naive.teardown()
    finally:
        await qa.close()
        await judge_llm.close()
        await gen_llm.close()

    missing = {n: len(items) - len(all_rows.get(n, {})) for n in ORDER if len(all_rows.get(n, {})) < len(items)}
    added = {n: len(all_rows.get(n, {})) - before[n] for n in ORDER}
    sessions_file = ckpt / "sessions.jsonl"
    if not args.report_only and any(added.values()):  # 会话审计：每次实际补跑题目的运行追加一条记录
        with sessions_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "started": session_started, "seconds": round(time.perf_counter() - t_start, 1),
                "added": {n: v for n, v in added.items() if v}, "judge_calls": judge_llm.usage.calls,
                "judge_tokens": judge_llm.usage.prompt_tokens + judge_llm.usage.completion_tokens,
                "status": "complete" if not missing else ("circuit_open" if circuit_open else "incomplete"),
            }, ensure_ascii=False) + "\n")
    cache_after = await qd.count_points(s.qdrant_cache_collection)
    naive_exists = await qd.get_qdrant_client().collection_exists(NAIVE_COLLECTION)
    if missing:
        log.error("以下实验组尚有未完成题目（重新运行即可从断点续跑）：%s", missing)
        await pg.dispose_engine()
        await qd.close_qdrant_client()
        return 1

    # ---- 汇总与报告 ----
    status_label = {"complete": "完成", "circuit_open": "熔断中止", "incomplete": "未完成", "interrupted": "中断"}
    sessions = [json.loads(ln) for ln in sessions_file.read_text(encoding="utf-8").splitlines() if ln.strip()] \
        if sessions_file.exists() else []
    for sess in sessions:
        sess["status_label"] = status_label.get(sess.get("status", ""), sess.get("status", ""))
    n_rows = sum(len(all_rows[n]) for n in ORDER)
    n_gate = sum(1 for n in ORDER for r in all_rows[n].values() if r.get("refused_by_gate"))
    usage_note = (f"{len(ORDER)} 组 × {len(items)} 题 = {n_rows} 题次 · LLM 生成 {n_rows - n_gate} 次、裁判打分 {n_rows - n_gate} 次"
                  f"（门控拒答 {n_gate} 题两者均免）")
    if sessions:
        usage_note += (f" · 共 {len(sessions)} 次会话、累计约 {sum(x.get('seconds') or 0 for x in sessions) / 60:.0f} 分钟"
                       "（逐题断点续跑）")
    async with pg.get_sessionmaker()() as session:
        n_parents = (await session.execute(select(func.count()).select_from(pg.ParentChunk))).scalar_one()
    extra = {
        "pg_version": (await pg.check_postgres_connection()).split(" on ")[0],
        "qdrant_version": await qd.check_qdrant_connection(),
        "n_parents": n_parents,
        "n_children": await qd.count_points(s.qdrant_children_collection),
        "naive_chunks": summaries["exp1"].get("naive_chunks", "—"), "concurrency": args.concurrency,
        "md_head": MarkdownGitRepo(s.md_git_repo_dir).head() or "-", "usage": usage_note,
    }
    env = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "table": environment(s, extra),
           "n_parents": extra["n_parents"], "concurrency": args.concurrency, "judge_model": s.chat_model,
           "cache_before": cache_before, "cache_after": cache_after, "sessions": sessions}
    items_by_id = {it["id"]: it for it in items}
    REPORT.write_text(render_report({"env": env, "items": items_by_id, "rows": all_rows, "summaries": summaries}),
                      encoding="utf-8")
    RESULTS.write_text(json.dumps({
        "meta": {"fingerprint": fp, "generated_at": env["generated_at"], "dataset": str(DATASET.relative_to(ROOT)),
                 "n_items": len(items), "cache_before": cache_before, "cache_after": cache_after,
                 "systems": SYSTEM_LABELS},
        "summaries": summaries,
        "rows": {n: [all_rows[n][it["id"]] for it in items] for n in ORDER},
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n" + "=" * 100)
    print(f" {'系统':<46}{'Hit@5':>8}{'MRR@5':>8}{'污染率':>8}{'Faith':>8}{'Acc':>8}{'拒答Acc':>9}{'F1':>7}")
    for n in ORDER:
        m = summaries[n]
        f = lambda v: "   —" if v is None else f"{v:.3f}"  # noqa: E731
        print(f" {SYSTEM_LABELS[n]:<46}{f(m.get('hit_rate_at_5')):>8}{f(m.get('mrr_at_5')):>8}"
              f"{f(m.get('cross_chip_pollution')):>8}{f(m['faithfulness']):>8}{f(m['answer_accuracy']):>8}"
              f"{f(m['rejection_accuracy']):>9}{f(m['f1']):>7}")
    print(f"\n query_cache 条目数 {cache_before} → {cache_after}（缓存全程未读写）| 临时集合 {NAIVE_COLLECTION} "
          f"{'仍存在' if naive_exists else '已清理'}")
    print(f" 报告：{REPORT.relative_to(ROOT)} | 逐题结果：{RESULTS.relative_to(ROOT)}")
    await pg.dispose_engine()
    await qd.close_qdrant_client()
    return 0 if cache_after == cache_before else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="四组消融实验评测")
    ap.add_argument("--systems", nargs="*", default=list(ORDER), choices=list(ORDER))
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--breaker", type=int, default=8, help="连续失败 N 题即熔断停止（防止 API 不可用时空跑）")
    ap.add_argument("--limit", type=int, default=None, help="冒烟测试：每个题型仅取前 N 题（使用独立检查点目录）")
    ap.add_argument("--keep-naive-index", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    sys.exit(asyncio.run(main(ap.parse_args())))
