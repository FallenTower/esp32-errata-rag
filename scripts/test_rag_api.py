"""Milestone 3 端到端测试：混合检索 / Cross-Encoder 精排 / 双校验缓存 / SSE 流式问答 / 溯源锚点。

默认自动启动 uvicorn（127.0.0.1:8765），测试结束后优雅关闭；也可用 --base-url 指向已运行的服务。
    python scripts/test_rag_api.py
    python scripts/test_rag_api.py --base-url http://127.0.0.1:8000

前置：已运行 run_etl_and_sync.py 完成入库。退出码 0 = 全部通过。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from src.db import postgres as pg  # noqa: E402
from src.retrieval.generator import ANCHOR_RE, SECTION_TITLES  # noqa: E402
from src.retrieval.hybrid_search import Candidate  # noqa: E402
from src.retrieval.reranker import DashScopeReranker, rerank_candidates  # noqa: E402

Q_S3 = "ESP32-S3 的 SAR ADC2 数字控制器（DMA）能正常使用吗？哪些晶圆版本受影响，应该如何规避？"
Q_S3_VARIANT = "ESP32-S3的SAR ADC2数字控制器(DMA)能正常使用吗?哪些晶圆版本受影响,应该如何规避"
Q_C3 = "ESP32-C3 的 SAR ADC2 数字控制器（DMA）能正常使用吗？哪些晶圆版本受影响？"
Q_MULTI = "ESP32-S3 和 ESP32-C3 的 SAR ADC2 DMA 问题分别影响哪些晶圆版本？"
Q_CAN = "ESP32 的 CAN 控制器在总线关闭恢复后发送的数据出错，有什么规避办法？"
Q_REG = "ESP32 通过 0x3FF40000 地址连续写 UART_FIFO_REG 时数据丢失怎么办？"
Q_REFUSE = "ESP32-S3 的产品外壳推荐使用什么颜色？"


class Checks:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, bool, str]] = []

    def add(self, case: str, name: str, ok: Any, detail: Any = "") -> bool:
        self.rows.append((case, name, bool(ok), str(detail)[:220]))
        return bool(ok)

    @property
    def ok(self) -> bool:
        return bool(self.rows) and all(r[2] for r in self.rows)

    def print(self) -> None:
        print("\n" + "=" * 104)
        print(" Milestone 3 端到端测试报告")
        print("=" * 104)
        case = None
        for c, name, ok, detail in self.rows:
            if c != case:
                print(f"\n {c}")
                case = c
            print(f"   {'✅' if ok else '❌'} {name}  {detail}")
        passed = sum(r[2] for r in self.rows)
        print("\n" + "=" * 104)
        print(f" 结果: {'ALL PASSED' if self.ok else 'FAILED'} ({passed}/{len(self.rows)})\n")


# =============================================================================
# 工具
# =============================================================================
async def sse_ask(client: httpx.AsyncClient, payload: dict[str, Any]) -> dict[str, Any]:
    """逐行消费 SSE，记录每个事件的到达时间。"""
    events: list[tuple[str, dict, float]] = []
    t0 = time.perf_counter()
    async with client.stream("POST", "/api/v1/ask/stream", json=payload) as resp:
        status, ctype = resp.status_code, resp.headers.get("content-type", "")
        ev_type, data_lines = None, []
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif line == "" and ev_type:
                events.append((ev_type, json.loads("\n".join(data_lines)), time.perf_counter() - t0))
                ev_type, data_lines = None, []
    types = [e[0] for e in events]
    deltas = [e for e in events if e[0] == "delta"]
    done = next((e[1] for e in events if e[0] == "done"), {})
    return {
        "status": status, "content_type": ctype, "types": types, "events": events,
        "meta": next((e[1] for e in events if e[0] == "meta"), {}),
        "retrieval": next((e[1] for e in events if e[0] == "retrieval"), {}),
        "done": done, "answer": "".join(e[1]["content"] for e in deltas),
        "n_delta": len(deltas), "first_delta_s": deltas[0][2] if deltas else None,
        "done_s": next((e[2] for e in events if e[0] == "done"), None),
    }


def anchors_of(text: str) -> list[tuple[str, str, str]]:
    return [(m["chip"], m["errata"].strip(), m["page"]) for m in ANCHOR_RE.finditer(text)]


async def anchors_exist_in_pg(anchors: list[tuple[str, str, str]]) -> tuple[bool, list]:
    """逐个锚点回表核对：芯片 + 勘误编号对应的父块存在且页码一致。"""
    bad = []
    async with pg.get_sessionmaker()() as s:
        for chip, errata, page in set(anchors):
            row = (await s.execute(select(pg.ParentChunk.page_num).where(
                pg.ParentChunk.chip_model == chip, pg.ParentChunk.errata_id == errata))).first()
            if row is None or str(row[0]) != page:
                bad.append((chip, errata, page, None if row is None else row[0]))
    return not bad, bad


def start_server(port: int) -> tuple[subprocess.Popen, Path]:
    log_path = ROOT / ".cache" / "test_rag_api_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, stdout=log_path.open("w"), stderr=subprocess.STDOUT, env=os.environ.copy(),
    )
    return proc, log_path


async def wait_healthy(client: httpx.AsyncClient, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = await client.get("/health")
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)
    raise TimeoutError("服务未在规定时间内就绪")


# =============================================================================
# 测试
# =============================================================================
async def run(client: httpx.AsyncClient, ck: Checks) -> None:
    health = await wait_healthy(client)
    ck.add("0. 服务与数据", "GET /health", health.get("status") == "ok", health)
    stats = (await client.get("/api/v1/admin/stats")).json()
    ck.add("0. 服务与数据", "入库数据规模", stats["documents"] == 9 and stats["parent_chunks"] == 114
           and stats["children_points"] == 417,
           f"文档 {stats['documents']} | 父块 {stats['parent_chunks']} | 子块 {stats['children_points']}")
    r = await client.delete("/api/v1/admin/cache")
    ck.add("0. 服务与数据", "清空语义缓存（测试前置）", r.status_code == 200 and r.json()["l2_remaining"] == 0, r.json())

    # ---------------- 1. 流式问答 + 锚点格式 ----------------
    case = "1. SSE 流式问答 + 溯源锚点（ESP32-S3 / ADC-183）"
    res = await sse_ask(client, {"question": Q_S3})
    s3_answer = res["answer"]
    ck.add(case, "HTTP 200 + text/event-stream", res["status"] == 200 and "text/event-stream" in res["content_type"],
           res["content_type"])
    ck.add(case, "事件序列 meta → retrieval → delta… → done",
           res["types"][:2] == ["meta", "retrieval"] and res["types"][-1] == "done" and res["n_delta"] >= 5,
           f"{res['types'][:3]}…{res['types'][-1]}，delta {res['n_delta']} 个")
    ck.add(case, "增量到达（首个 delta 明显早于 done）",
           res["first_delta_s"] is not None and res["done_s"] - res["first_delta_s"] > 0.5,
           f"首 delta {res['first_delta_s']:.2f}s，done {res['done_s']:.2f}s")
    rt = res["retrieval"]
    chips = {c["chip_model"] for c in rt["rrf_candidates"]}
    ck.add(case, "召回硬隔离：全部候选均为 ESP32-S3", chips == {"ESP32-S3"} and len(rt["rrf_candidates"]) <= 15,
           f"RRF 候选 {len(rt['rrf_candidates'])} 个，芯片 {sorted(chips)}，dense {rt['dense_hits']} / sparse {rt['sparse_hits']}")
    ck.add(case, "Cross-Encoder 精排 Top-5，Top-1 过门控",
           not rt["rerank_fallback"] and len(rt["reranked"]) <= 5 and rt["top_score"] >= 0.40
           and rt["reranked"][0]["errata_id"] == "ADC-183",
           f"Top-1 {rt['reranked'][0]['errata_id']} score={rt['top_score']:.3f}")
    positions = [s3_answer.find(t) for t in SECTION_TITLES]
    ck.add(case, "三段式结构完整且顺序正确", all(p >= 0 for p in positions) and positions == sorted(positions), positions)
    anchors = anchors_of(s3_answer)
    exist_ok, bad = await anchors_exist_in_pg(anchors)
    ck.add(case, "锚点格式 [来源: 芯片 勘误表 | 编号 | 页码] 且回表真实存在",
           anchors and exist_ok, f"{len(anchors)} 个锚点，示例 {anchors[0] if anchors else '-'}，无效 {bad}")
    ck.add(case, "锚点仅指向目标芯片且引用 ADC-183",
           {a[0] for a in anchors} == {"ESP32-S3"} and any(a[1] == "ADC-183" for a in anchors),
           sorted({f"{a[0]}/{a[1]}/P{a[2]}" for a in anchors}))
    ck.add(case, "服务端锚点校验通过", res["done"].get("citation_check", {}).get("ok"), res["done"].get("citation_check"))
    print("\n----- 示例答案（ESP32-S3）-----\n" + s3_answer + "\n-------------------------------")

    # ---------------- 2. 同名勘误跨型号隔离 ----------------
    case = "2. 同名勘误跨型号隔离（ESP32-C3 同样存在 ADC-183）"
    res = await sse_ask(client, {"question": Q_C3})
    chips = {c["chip_model"] for c in res["retrieval"]["rrf_candidates"]}
    anchors = anchors_of(res["answer"])
    exist_ok, bad = await anchors_exist_in_pg(anchors)
    ck.add(case, "召回候选全部为 ESP32-C3", chips == {"ESP32-C3"}, sorted(chips))
    ck.add(case, "锚点全部为 ESP32-C3 且真实存在", anchors and {a[0] for a in anchors} == {"ESP32-C3"} and exist_ok,
           sorted({f"{a[0]}/{a[1]}/P{a[2]}" for a in anchors}))

    # ---------------- 3. 多芯片路由 ----------------
    case = "3. 多芯片路由（ESP32-S3 + ESP32-C3）"
    res = await sse_ask(client, {"question": Q_MULTI})
    qa_chips = res["meta"]["query_analysis"]["chips"]
    chips = {c["chip_model"] for c in res["retrieval"]["rrf_candidates"]}
    anchors = anchors_of(res["answer"])
    ck.add(case, "识别出两个目标芯片", sorted(qa_chips) == ["ESP32-C3", "ESP32-S3"], qa_chips)
    ck.add(case, "候选仅来自这两个芯片", chips <= {"ESP32-C3", "ESP32-S3"} and len(chips) == 2, sorted(chips))
    ck.add(case, "答案分别引用两个芯片", {a[0] for a in anchors} == {"ESP32-C3", "ESP32-S3"},
           sorted({f"{a[0]}/{a[1]}" for a in anchors}))

    # ---------------- 4. 术语扩展 ----------------
    case = "4. 硬件术语扩展（CAN → TWAI）"
    res = await sse_ask(client, {"question": Q_CAN})
    exp = res["meta"]["query_analysis"]["expansions"]
    top = [c["errata_id"] for c in res["retrieval"]["reranked"]]
    anchors = anchors_of(res["answer"])
    ck.add(case, "扩展词包含 TWAI", "TWAI" in exp, exp)
    ck.add(case, "精排 Top-5 命中 TWAI-3.13.3", "TWAI-3.13.3" in top, top)
    ck.add(case, "答案引用 TWAI-3.13.3", any(a[1] == "TWAI-3.13.3" for a in anchors),
           sorted({a[1] for a in anchors}))

    # ---------------- 5. BM25 精确匹配 ----------------
    case = "5. BM25 稀疏路精确匹配（十六进制地址 / 寄存器名）"
    r = (await client.post("/api/v1/retrieve", json={"question": Q_REG})).json()
    cpu33 = [c for c in r["rrf_candidates"] if c["errata_id"] == "CPU-3.3"]
    best_sparse = min((c["sparse_rank"] for c in cpu33 if c["sparse_rank"]), default=None)
    ck.add(case, "稀疏路将 CPU-3.3 寄存器表子块排进前 3", best_sparse is not None and best_sparse <= 3,
           f"CPU-3.3 最佳 sparse_rank={best_sparse}")
    ck.add(case, "精排 Top-1 为 CPU-3.3", r["reranked"] and r["reranked"][0]["errata_id"] == "CPU-3.3",
           f"Top-1 {r['reranked'][0]['errata_id'] if r['reranked'] else '-'} score={r['top_score']}")

    # ---------------- 6. 置信度门控 ----------------
    case = "6. 置信度门控（Top-1 < 0.40 拒答，阻断 LLM）"
    res = await sse_ask(client, {"question": Q_REFUSE})
    done = res["done"]
    ck.add(case, "触发标准拒答", done.get("refused") is True and "不作推测性回答" in res["answer"],
           f"top_score={done.get('top_score')}")
    ck.add(case, "未调用 LLM（无 usage / 无 LLM 计时）",
           "usage" not in done and "llm_total_ms" not in done.get("timings", {}), list(done.get("timings", {}))[:6])
    ck.add(case, "拒答结果不写入缓存", "cache_written" not in done or not done["cache_written"])

    # ---------------- 7. 双校验语义缓存 ----------------
    case = "7. 双校验语义缓存（L1 TTLCache + L2 Qdrant query_cache）"
    for _ in range(20):  # 等待异步写入落盘
        if (await client.get("/api/v1/admin/stats")).json()["cache"]["l2_entries"] >= 4:
            break
        await asyncio.sleep(0.5)
    l2_n = (await client.get("/api/v1/admin/stats")).json()["cache"]["l2_entries"]
    ck.add(case, "答案异步写入 Qdrant query_cache", l2_n >= 4, f"缓存条目 {l2_n}")
    t = time.perf_counter()
    r = (await client.post("/api/v1/ask", json={"question": Q_S3})).json()
    dt = time.perf_counter() - t
    ck.add(case, "同一问题 → L1 命中（无模型调用）", r.get("cached") and r["cache"]["level"] == "l1"
           and r["answer"] == s3_answer and dt < 1.0, f"{dt * 1000:.0f} ms")
    await client.delete("/api/v1/admin/cache", params={"level": "l1"})
    r = (await client.post("/api/v1/ask", json={"question": Q_S3_VARIANT})).json()
    sim = (r.get("cache") or {}).get("similarity")
    ck.add(case, "清空 L1 后改写标点 / 空格 → L2 语义命中（相似度 > 0.94）",
           r.get("cached") and r["cache"]["level"] == "l2" and sim and sim > 0.94, f"similarity={sim}")
    # 同芯片语义等价：用 S3 的问句但指定 ESP32-C3，应命中用例 2 中缓存的 C3 同义问题（芯片集合一致）
    r = (await client.post("/api/v1/ask", json={"question": Q_S3, "chip_models": ["ESP32-C3"]})).json()
    anchors = anchors_of(r.get("answer", ""))
    ck.add(case, "同芯片语义等价问题 → 复用 ESP32-C3 缓存答案",
           r.get("cached") and r["cache"]["level"] == "l2" and r["cache"]["cached_query"] == Q_C3
           and {a[0] for a in anchors} == {"ESP32-C3"},
           f"similarity={(r.get('cache') or {}).get('similarity')}，锚点芯片 {sorted({a[0] for a in anchors})}")

    # 芯片集合校验：清掉 C3 条目后，用 [S3, C3] 提问。仅含 S3 的缓存条目能通过 Qdrant MatchAny 预过滤
    # 且相似度≈1.0，只能被代码层“芯片集合完全一致”校验拦下
    await client.delete("/api/v1/admin/cache", params={"chip_model": "ESP32-C3"})
    from src.db import qdrant_client as qd
    from src.ingestion.vectorizer import DenseEmbedder
    from src.retrieval.query_analyzer import QueryAnalyzer
    emb = DenseEmbedder()
    try:
        multi = QueryAnalyzer().analyze(Q_S3, ["ESP32-S3", "ESP32-C3"])
        raw = await qd.search_cache((await emb.embed([multi.dense_text]))[0], multi.chips, 0, 0.94)
    finally:
        await emb.close()
        await qd.close_qdrant_client()
    decoy = [(round(p.score, 4), p.payload["chip_model"]) for p in raw]
    ck.add(case, "预过滤后确有相似度 > 0.94 但芯片集合不同的缓存条目",
           any(sorted(p.payload["chip_model"]) != sorted(multi.chips) for p in raw), decoy)
    res = await sse_ask(client, {"question": Q_S3, "chip_models": ["ESP32-S3", "ESP32-C3"]})
    anchors = anchors_of(res["answer"])
    ck.add(case, "芯片集合不一致 → 双重校验拒绝复用，重新检索生成",
           res["meta"].get("cache", {}).get("level") == "miss" and not res["done"].get("cached")
           and {a[0] for a in anchors} <= {"ESP32-S3", "ESP32-C3"} and anchors,
           f"cache={res['meta'].get('cache')}，锚点芯片 {sorted({a[0] for a in anchors})}")
    r = (await client.post("/api/v1/ask", json={"question": Q_S3, "use_cache": False})).json()
    ck.add(case, "use_cache=false 时绕过缓存", not r.get("cached") and r.get("meta", {}).get("cache", {}).get("level") == "off")

    # ---------------- 8. 精排降级 ----------------
    case = "8. Cross-Encoder 精排异常降级（RRF 归一化分）"
    r = (await client.post("/api/v1/retrieve", json={"question": Q_S3, "with_text": True})).json()
    cands = [Candidate(**{k: v for k, v in c.items() if k in Candidate.__dataclass_fields__})
             for c in r["rrf_candidates"]]
    broken = DashScopeReranker(url="http://127.0.0.1:9/unreachable", max_retries=0)
    try:
        fb = await rerank_candidates(broken, Q_S3, cands, 5)
    finally:
        await broken.close()
    rrf_order = [c.point_id for c in sorted(cands, key=lambda c: c.rrf_score, reverse=True)[:5]]
    ck.add(case, "精排接口不可达 → fallback=True，不抛异常", fb.fallback and fb.error, (fb.error or "")[:80])
    ck.add(case, "降级排序与 RRF 排序一致，分数归一化到 [0,1]",
           [c.point_id for c in fb.candidates] == rrf_order and all(0 <= c.final_score <= 1 for c in fb.candidates),
           [round(c.final_score, 3) for c in fb.candidates])

    # ---------------- 9. 管理端点 ----------------
    case = "9. 管理端点"
    r = await client.post("/api/v1/admin/sync", json={"full_scan": False})
    ck.add(case, "POST /admin/sync（已同步 → noop）", r.status_code == 200 and r.json()["mode"] == "noop"
           and r.json()["ok"], {k: r.json()[k] for k in ("mode", "added", "updated", "deleted")})
    r = await client.get("/api/v1/admin/sync-logs", params={"limit": 5})
    ck.add(case, "GET /admin/sync-logs", r.status_code == 200 and len(r.json()) >= 1, f"{len(r.json())} 条")
    r = await client.post("/api/v1/ask", json={"question": "x"})
    ck.add(case, "请求参数校验（问题过短 → 422）", r.status_code == 422)
    before = (await client.get("/api/v1/admin/stats")).json()["cache"]["l2_entries"]
    r = await client.delete("/api/v1/admin/cache", params={"chip_model": "ESP32-C3"})
    ck.add(case, "DELETE /admin/cache?chip_model=ESP32-C3 按芯片失效",
           r.status_code == 200 and r.json()["l2_remaining"] < before, f"{before} → {r.json()['l2_remaining']}")


async def main(args: argparse.Namespace) -> int:
    ck = Checks()
    proc: Optional[subprocess.Popen] = None
    base = args.base_url
    if not base:
        proc, log_path = start_server(args.port)
        base = f"http://127.0.0.1:{args.port}"
        print(f"已启动 uvicorn（pid={proc.pid}），日志: {log_path}")
    try:
        # trust_env=False：本地服务不走系统代理
        async with httpx.AsyncClient(base_url=base, timeout=180, trust_env=False) as client:
            await run(client, ck)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        ck.add("异常", type(exc).__name__, False, exc)
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGINT)  # 触发 lifespan 优雅关闭（等待缓存写入、关闭连接）
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        await pg.dispose_engine()
    ck.print()
    return 0 if ck.ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None, help="连接已运行的服务；为空则自动启动 uvicorn")
    ap.add_argument("--port", type=int, default=8765)
    sys.exit(asyncio.run(main(ap.parse_args())))
