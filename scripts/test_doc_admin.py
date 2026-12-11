"""文档管理端到端测试：新型号登记 / 删除与恢复 / 上传 / 解析失败隔离 / 一致性对账。

默认自动启动 uvicorn（127.0.0.1:8767），测试结束后优雅关闭：
    python scripts/test_doc_admin.py
    python scripts/test_doc_admin.py --base-url http://127.0.0.1:8000

前置：库处于 9 份文档、114 个父块、417 个子块的基线状态。测试结束时会恢复到该基线
（测试期间产生的 .trash 副本会被清理）。退出码 0 = 全部通过。
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from sqlalchemy import select

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.db import postgres as pg  # noqa: E402

BASE = "/api/v1/admin/documents"
DOCS, PARENTS, CHILDREN = 9, 114, 417
C6_PDF = "esp-chip-errata-zh_CN-master-esp32c6.pdf"
C5_MD_ID = "esp32-c5_errata"
Q_S3 = "ESP32-S3 的 SAR ADC2 数字控制器（DMA）能正常使用吗？"
Q_C5 = "ESP32-C5 的 SAR ADC2 读数偏差是什么？"

C5_MARKDOWN = """<!-- doc-meta: {"doc_id": "esp32-c5_errata", "chip_model": "ESP32-C5", "source_pdf": "test.pdf", "pdf_sha256": "%s", "page_count": 2, "parser": "test", "renderer": "1"} -->

# ESP32-C5 系列芯片勘误表 Version v0.1

<!-- page: 1 -->

# 1 芯片版本标识

ESP32-C5 芯片版本标识说明：本测试文档由 test_doc_admin.py 生成，用于验证新型号的登记与移除。

<!-- page: 2 -->

# 3 错误描述

## 3.1 [ADC-999] SAR ADC2 在特定条件下读数偏差

ESP32-C5 的 SAR ADC2 数字控制器在特定条件下可能出现读数偏差，影响晶圆版本 v0.0。
"""

GARBAGE_PDF = "esp-chip-errata-zh_CN-master-esp32c61.pdf"


class Checks:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, bool, str]] = []

    def add(self, case: str, name: str, ok: Any, detail: Any = "") -> bool:
        self.rows.append((case, name, bool(ok), str(detail)[:200]))
        return bool(ok)

    @property
    def ok(self) -> bool:
        return bool(self.rows) and all(r[2] for r in self.rows)

    def print(self) -> None:
        print("\n" + "=" * 100)
        print(" 文档管理端到端测试报告")
        print("=" * 100)
        case = None
        for c, name, ok, detail in self.rows:
            if c != case:
                print(f"\n {c}")
                case = c
            print(f"   {'✅' if ok else '❌'} {name}  {detail}")
        passed = sum(r[2] for r in self.rows)
        print("\n" + "=" * 100)
        print(f" 结果: {'ALL PASSED' if self.ok else 'FAILED'} ({passed}/{len(self.rows)})\n")


async def wait_task(client: httpx.AsyncClient, task_id: str, timeout: float = 600) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = (await client.get(f"{BASE}/tasks/{task_id}")).json()
        if task["status"] != "running":
            return task
        await asyncio.sleep(1)
    raise TimeoutError(f"任务 {task_id} 超时未结束")


async def start_and_wait(client: httpx.AsyncClient, resp: httpx.Response, ck: Checks, case: str,
                         name: str) -> dict[str, Any]:
    ck.add(case, f"{name}：已受理（202）", resp.status_code == 202, f"{resp.status_code} {resp.text[:120]}")
    task = await wait_task(client, resp.json()["task"]["id"])
    ok = task["status"] == "done" and task["result"].get("ok")
    actions = [(d["chip_model"], d["action"]) for d in task["result"].get("docs", [])]
    ck.add(case, f"{name}：后台任务成功", ok,
           "status={} {} mode={} docs={}".format(task["status"], task.get("error") or "",
                                                 task["result"].get("mode"), actions))
    print(f"   [{name}] 任务日志末尾：" + " | ".join(task["log"][-2:]))
    return task


async def stats(client: httpx.AsyncClient) -> dict[str, Any]:
    return (await client.get("/api/v1/admin/stats")).json()


async def chips_of(client: httpx.AsyncClient, question: str) -> Any:
    r = await client.post("/api/v1/retrieve", json={"question": question})
    return r.status_code, (r.json().get("query_analysis") or {}).get("chips"), r.text[:120]


def trash_files() -> set[str]:
    d = pg.get_settings().raw_pdf_dir / ".trash"
    return {p.name for p in d.glob("*.pdf")} if d.exists() else set()


def trio(st: dict[str, Any]) -> str:
    """“文档数/父块数/子块数”的简写，便于对照 9 / 114 / 417 基线。"""
    return "{}/{}/{}".format(st["documents"], st["parent_chunks"], st["children_points"])


async def run_async(client: httpx.AsyncClient, ck: Checks) -> None:
    s = get_settings()
    raw_dir: Path = s.raw_pdf_dir
    c6_pdf = raw_dir / C6_PDF
    c6_md = s.md_git_repo_dir / "esp32-c6_errata.md"
    trash_before = trash_files()
    created_trash: set[str] = set()
    c5_written = False

    # ---------------- 0. 基线 ----------------
    case = "0. 基线"
    st = await stats(client)
    if not ck.add(case, "库处于 9 / 114 / 417 基线", (st["documents"], st["parent_chunks"], st["children_points"])
                  == (DOCS, PARENTS, CHILDREN), trio(st)):
        return
    ck.add(case, "ESP32-C6 的 PDF 与 Markdown 就位", c6_pdf.exists() and c6_md.exists())
    c6_md_original = c6_md.read_text(encoding="utf-8")

    try:
        # ---------------- 1. 列表与一致性 ----------------
        case = "1. 文档列表与本地一致性"
        r = await client.get(BASE)
        data = r.json()
        rows = data["documents"]
        ck.add(case, "GET /admin/documents 返回 200", r.status_code == 200, r.status_code)
        ck.add(case, "列出 9 款芯片且状态均为已入库", len(rows) == DOCS and all(x["status"] == "ok" for x in rows),
               [(x["chip_model"], x["status"]) for x in rows])
        ck.add(case, "无无法识别型号的 PDF、当前无任务", not data["unrecognized_pdfs"] and not data["busy"]
               and data["running_task"] is None)
        ck.add(case, "auth_required 字段存在", isinstance(data["auth_required"], bool), data["auth_required"])
        r = await client.get(BASE + "/check", params={"filename": "esp-chip-errata-zh_CN-master-esp32c5.pdf"})
        ck.add(case, "预检查：esp32c5.pdf → ESP32-C5（尚未登记）",
               r.status_code == 200 and r.json() == {"filename": "esp-chip-errata-zh_CN-master-esp32c5.pdf",
                                                     "chip_model": "ESP32-C5", "exists": False}, r.text[:100])
        r = await client.get(BASE + "/check", params={"filename": "../../etc/passwd"})
        ck.add(case, "预检查：非 PDF 文件名被拒绝", r.status_code == 422, r.text[:80])
        r = await client.get(BASE + "/tasks/not-exist")
        ck.add(case, "查询不存在的任务返回 404", r.status_code == 404)

        # ---------------- 2. 未登记型号 ----------------
        case = "2. 未登记型号不会被误判为其他芯片"
        code, chips, body = await chips_of(client, Q_C5)
        ck.add(case, "提问 ESP32-C5 → 422 未知芯片型号（而不是转到经典款 ESP32）",
               code == 422 and "未知芯片型号" in body and "ESP32-C5" in body, f"{code} {body[:60]}")
        r = await client.post("/api/v1/ask/stream", json={"question": Q_S3, "chip_models": ["ESP32-C5"]})
        ck.add(case, "显式指定未登记型号 → 422", r.status_code == 422, f"{r.status_code} {r.text[:60]}")
        code, chips, body = await chips_of(client, Q_S3)
        ck.add(case, "已登记型号的检索不受影响", code == 200 and chips == ["ESP32-S3"], f"{code} {chips}")

        # ---------------- 3. 新型号入库 ----------------
        case = "3. 新型号入库（以 Docling 解析产物 Markdown 模拟，新型号无需改代码或重启）"
        c5_md = s.md_git_repo_dir / f"{C5_MD_ID}.md"
        c5_md.write_text(C5_MARKDOWN % ("0" * 64), encoding="utf-8", newline="\n")
        c5_written = True
        task = await start_and_wait(client, await client.post(BASE + "/sync"), ck, case, "对账并修复")
        st = await stats(client)
        ck.add(case, "ESP32-C5 已写入文档表", st["documents"] == DOCS + 1
               and st["parent_chunks_per_chip"].get("ESP32-C5") == 2, st["parent_chunks_per_chip"].get("ESP32-C5"))
        async with pg.get_sessionmaker()() as session:
            values = (await session.execute(select(pg.Document.chip_model))).scalars().all()
        ck.add(case, "芯片字段为普通字符串", all(type(v) is str for v in values) and "ESP32-C5" in values,
               sorted(v for v in values if v == "ESP32-C5"))
        code, chips, body = await chips_of(client, Q_C5)
        ck.add(case, "提问 ESP32-C5 → 只检索 ESP32-C5", code == 200 and chips == ["ESP32-C5"], f"{code} {chips}")
        code, chips, body = await chips_of(client, "C5 的 ADC 读数偏差是什么？")
        ck.add(case, "简写 C5 → ESP32-C5", code == 200 and chips == ["ESP32-C5"], f"{code} {chips}")
        code, chips, body = await chips_of(client, "哪些芯片的 SAR ADC 有勘误？")
        ck.add(case, "“哪些芯片”包含新型号（共 10 款）", code == 200 and len(chips or []) == DOCS + 1, chips)
        rows = {x["chip_model"]: x for x in (await client.get(BASE)).json()["documents"]}
        ck.add(case, "文档列表出现 ESP32-C5", "ESP32-C5" in rows, sorted(rows))
        ck.add(case, "一致性校验通过", task["result"].get("consistency") is True)

        # ---------------- 4. 移除新型号 ----------------
        case = "4. 移除新型号"
        r = await client.delete(f"{BASE}/{C5_MD_ID}")
        task = await start_and_wait(client, r, ck, case, "删除 ESP32-C5")
        ck.add(case, "任务结果为 removed", [d["action"] for d in task["result"]["docs"]] == ["removed"])
        st = await stats(client)
        ck.add(case, "文档表恢复为 9 份、父块 114", (st["documents"], st["parent_chunks"]) == (DOCS, PARENTS),
               "{}/{}".format(st["documents"], st["parent_chunks"]))
        ck.add(case, "Markdown 已从仓库删除", not c5_md.exists())
        code, chips, body = await chips_of(client, Q_C5)
        ck.add(case, "移除后提问 ESP32-C5 → 422", code == 422, f"{code}")
        c5_written = False

        # ---------------- 5. 删除并恢复已有文档 ----------------
        case = "5. 删除已有文档（PDF 移入 .trash）并重新入库"
        r = await client.delete(f"{BASE}/esp32-c6_errata")
        trashed = r.json().get("trashed", []) if r.status_code == 202 else []
        task = await start_and_wait(client, r, ck, case, "删除 ESP32-C6")
        created_trash.update(trashed)
        ck.add(case, "本地 PDF 已移入 .trash", not c6_pdf.exists() and len(trashed) == 1
               and all((raw_dir / ".trash" / n).exists() for n in trashed), trashed)
        ck.add(case, "Markdown 已删除", not c6_md.exists())
        st = await stats(client)
        rows = (await client.get(BASE)).json()["documents"]
        ck.add(case, "库中不再有 ESP32-C6，共 8 份", st["documents"] == DOCS - 1
               and "ESP32-C6" not in {x["chip_model"] for x in rows}, st["documents"])
        code, chips, body = await chips_of(client, "ESP32-C6 的 SAR ADC2 能正常使用吗？")
        ck.add(case, "提问 ESP32-C6 → 422", code == 422, f"{code}")
        c6_children = st["children_points"]
        ck.add(case, "Qdrant 子块相应减少", CHILDREN - c6_children > 0, f"{CHILDREN} → {c6_children}")
        os.replace(raw_dir / ".trash" / trashed[0], c6_pdf)  # 恢复：把 PDF 从 .trash 移回
        created_trash.discard(trashed[0])
        task = await start_and_wait(client, await client.post(BASE + "/sync"), ck, case, "恢复 ESP32-C6")
        ck.add(case, "重新解析出的 Markdown 与删除前逐字一致",
               c6_md.exists() and c6_md.read_text(encoding="utf-8") == c6_md_original)
        st = await stats(client)
        ck.add(case, "库恢复为 9 / 114 / 417", (st["documents"], st["parent_chunks"], st["children_points"])
               == (DOCS, PARENTS, CHILDREN), trio(st))
        rows = (await client.get(BASE)).json()["documents"]
        ck.add(case, "文档列表 9 款且状态均为已入库", len(rows) == DOCS and all(x["status"] == "ok" for x in rows))

        # ---------------- 6. 上传 ----------------
        case = "6. 上传 PDF（覆盖同名文件）"
        p4_name = "esp-chip-errata-zh_CN-master-esp32p4.pdf"
        p4_bytes = (raw_dir / p4_name).read_bytes()
        r = await client.post(BASE, params={"filename": p4_name}, content=p4_bytes,
                              headers={"Content-Type": "application/pdf"})
        task = await start_and_wait(client, r, ck, case, "上传 ESP32-P4")
        created_trash.update(r.json().get("replaced", []) if r.status_code == 202 else [])
        parsed = {p["chip_model"]: p for p in task["result"].get("parsed", [])}
        ck.add(case, "内容未变 → 跳过解析、同步无动作",
               parsed.get("ESP32-P4", {}).get("status") == "skipped" and task["result"].get("mode") == "noop",
               "{} / {}".format(parsed.get("ESP32-P4", {}).get("status"), task["result"].get("mode")))
        ck.add(case, "本地 PDF 仍在且内容一致", (raw_dir / p4_name).read_bytes() == p4_bytes)
        r = await client.post(BASE, params={"filename": "notes.txt"}, content=b"%PDF-1.4 x")
        ck.add(case, "非 PDF 文件名 → 422", r.status_code == 422, r.text[:70])
        r = await client.post(BASE, params={"filename": "manual.pdf"}, content=b"%PDF-1.4 x")
        ck.add(case, "文件名无法识别型号 → 422", r.status_code == 422, r.text[:70])
        r = await client.post(BASE, params={"filename": "esp-chip-errata-zh_CN-master-esp32s3.pdf"}, content=b"hello")
        ck.add(case, "内容不是 PDF → 422", r.status_code == 422, r.text[:70])
        ck.add(case, "无效上传没有留下临时文件",
               not [p.name for p in raw_dir.iterdir() if p.name.startswith(".") and p.name.endswith(".part")])

        # ---------------- 7. 解析失败隔离 ----------------
        case = "7. 损坏 PDF 的解析失败不影响其他文档"
        (raw_dir / GARBAGE_PDF).write_bytes(b"%PDF-1.4\nthis is not a real pdf\n")
        r = await client.post(BASE, params={"filename": GARBAGE_PDF}, content=(raw_dir / GARBAGE_PDF).read_bytes(),
                              headers={"Content-Type": "application/pdf"})
        task_id = r.json()["task"]["id"] if r.status_code == 202 else ""
        ck.add(case, "上传被受理（202）", r.status_code == 202, f"{r.status_code} {r.text[:80]}")
        task = await wait_task(client, task_id)
        parsed = {p["chip_model"]: p for p in task["result"].get("parsed", [])}
        err = str(task.get("error") or "")[:90]
        ck.add(case, "后台任务以失败结束并给出原因", task["status"] == "failed" and task["error"]
               and parsed.get("ESP32-C61", {}).get("status") == "failed",
               "status=" + task["status"] + " error=" + err)
        st = await stats(client)
        ck.add(case, "库中没有写入空壳文档，仍为 9 / 114 / 417",
               (st["documents"], st["parent_chunks"], st["children_points"]) == (DOCS, PARENTS, CHILDREN),
               trio(st))
        ck.add(case, "没有把空壳 Markdown 写入仓库", not (s.md_git_repo_dir / "esp32-c61_errata.md").exists())
        (raw_dir / GARBAGE_PDF).unlink()  # 清理测试生成的损坏文件
        task = await start_and_wait(client, await client.post(BASE + "/sync"), ck, case, "清理后再对账")
        rows = (await client.get(BASE)).json()["documents"]
        ck.add(case, "后续更新恢复正常，列表 9 款均为已入库", len(rows) == DOCS and all(x["status"] == "ok" for x in rows))

        # ---------------- 8. 聊天页 ----------------
        case = "8. 聊天页"
        html = (await client.get("/ui/")).text
        ck.add(case, "页面包含文档管理入口与面板",
               'id="docs-toggle"' in html and 'id="docs-panel" hidden' in html and "/ui/documents.js" in html)
        js = (await client.get("/ui/documents.js")).text
        ck.add(case, "documents.js 可访问", len(js) > 3000, f"{len(js)} 字符")
    finally:
        # 恢复基线：无论中途是否失败，都把文件放回原位，再对账一次使库与本地一致
        if not c6_pdf.exists():
            for n in sorted(trash_files() - trash_before):
                if n.endswith(C6_PDF):
                    os.replace(raw_dir / ".trash" / n, c6_pdf)
                    break
        (raw_dir / GARBAGE_PDF).unlink(missing_ok=True)
        if c5_written:
            (s.md_git_repo_dir / f"{C5_MD_ID}.md").unlink(missing_ok=True)
        for n in trash_files() - trash_before:  # 只清理本次测试产生的 .trash 副本
            (raw_dir / ".trash" / n).unlink(missing_ok=True)
        try:
            st = await stats(client)
            if (st["documents"], st["parent_chunks"], st["children_points"]) != (DOCS, PARENTS, CHILDREN):
                print(" 测试未正常结束，正在重新对账以恢复基线…")
                await wait_task(client, (await client.post(BASE + "/sync")).json()["task"]["id"])
            st = await stats(client)
            leftover = trash_files() - trash_before
            ck.add("清理", "测试结束后库与本地文件回到基线",
                   (st["documents"], st["parent_chunks"], st["children_points"]) == (DOCS, PARENTS, CHILDREN)
                   and c6_pdf.exists() and not leftover,
                   trio(st) + "，残留 " + str(sorted(leftover)))
        except Exception as exc:  # noqa: BLE001
            ck.add("清理", "恢复基线时出错，请手动检查 data/raw_pdfs 与 .trash", False, exc)


def start_server(port: int) -> tuple[subprocess.Popen, Path]:
    log_path = ROOT / ".cache" / "test_doc_admin_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, stdout=log_path.open("w"), stderr=subprocess.STDOUT, env=os.environ.copy(),
    )
    return proc, log_path


async def wait_healthy(client: httpx.AsyncClient, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if (await client.get("/health")).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)
    raise TimeoutError("服务未在规定时间内就绪")


async def main(args: argparse.Namespace) -> int:
    ck = Checks()
    proc: Optional[subprocess.Popen] = None
    base = args.base_url
    if not base:
        proc, log_path = start_server(args.port)
        base = f"http://127.0.0.1:{args.port}"
        print(f"已启动 uvicorn（pid={proc.pid}），日志: {log_path}")
    try:
        async with httpx.AsyncClient(base_url=base, timeout=60, trust_env=False) as client:
            await wait_healthy(client)
            await run_async(client, ck)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        ck.add("异常", type(exc).__name__, False, exc)
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        await pg.dispose_engine()
    ck.print()
    return 0 if ck.ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None, help="连接已运行的服务；为空则自动启动 uvicorn")
    ap.add_argument("--port", type=int, default=8767)
    sys.exit(asyncio.run(main(ap.parse_args())))
