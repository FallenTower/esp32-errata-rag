"""文档管理端到端测试：单一“更新资料”入口（按文件夹中的实际 PDF 新增 / 更新 / 移除）。

默认自动启动 uvicorn（127.0.0.1:8767），测试结束后优雅关闭：
    python scripts/test_doc_admin.py
    python scripts/test_doc_admin.py --base-url http://127.0.0.1:8000

前置：Markdown 仓库干净且已同步、文件夹中没有无法识别型号的 PDF。
基线取运行时的实际状态（不写死文档数量），测试结束时恢复到该基线。退出码 0 = 全部通过。
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.db import postgres as pg  # noqa: E402

BASE = "/api/v1/admin/documents"
HOLD_DIR = ROOT / ".cache" / "test_doc_admin_hold"
ABSENT_CANDIDATES = ("ESP32-C61", "ESP32-C62", "ESP32-C63", "ESP32-C9")  # 取第一个库里没有的型号
QUESTION = "{} 的 SAR ADC2 读数偏差是什么？"

# 模拟 Docling 解析产物：真实流程中该文件由解析 PDF 生成，这里用它验证“新型号入库”之后的全部环节
SYNTHETIC_MD = """<!-- doc-meta: {"doc_id": "%s", "chip_model": "%s", "source_pdf": "test.pdf", "pdf_sha256": "%s", "page_count": 2, "parser": "test", "renderer": "1"} -->

# 系列芯片勘误表 Version v0.1

<!-- page: 1 -->

# 1 芯片版本标识

芯片版本标识说明：本测试文档由 test_doc_admin.py 生成，用于验证新型号的登记与移除。

<!-- page: 2 -->

# 3 错误描述

## 3.1 [ADC-999] SAR ADC2 在特定条件下读数偏差

SAR ADC2 数字控制器在特定条件下可能出现读数偏差，影响晶圆版本 v0.0。
"""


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
                print("\n " + c)
                case = c
            print("   {} {}  {}".format("✅" if ok else "❌", name, detail))
        passed = sum(r[2] for r in self.rows)
        print("\n" + "=" * 100)
        print(" 结果: {} ({}/{})\n".format("ALL PASSED" if self.ok else "FAILED", passed, len(self.rows)))


async def wait_task(client: httpx.AsyncClient, task_id: str, timeout: float = 600) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = (await client.get(BASE + "/tasks/" + task_id)).json()
        if task["status"] != "running":
            return task
        await asyncio.sleep(1)
    raise TimeoutError("任务 " + task_id + " 超时未结束")


async def update_and_wait(client: httpx.AsyncClient, ck: Checks, case: str, name: str) -> dict[str, Any]:
    """点击“更新资料”并等待后台任务结束，返回任务结果。"""
    r = await client.post(BASE + "/sync")
    accepted = r.status_code == 202
    ck.add(case, name + "：已受理（202）", accepted, "{} {}".format(r.status_code, r.text[:120]))
    if not accepted:
        return {}
    task = await wait_task(client, r.json()["task"]["id"])
    actions = [(d["chip_model"], d["action"]) for d in task["result"].get("docs", [])]
    ck.add(case, name + "：后台任务成功", task["status"] == "done" and task["result"].get("ok"),
           "status={} {} mode={} docs={}".format(task["status"], task.get("error") or "",
                                                 task["result"].get("mode"), actions))
    print("   [{}] 任务日志末尾：{}".format(name, " | ".join(task["log"][-2:])))
    return task


async def stats(client: httpx.AsyncClient) -> tuple[int, int, int]:
    st = (await client.get("/api/v1/admin/stats")).json()
    return st["documents"], st["parent_chunks"], st["children_points"]


async def doc_list(client: httpx.AsyncClient) -> dict[str, Any]:
    return (await client.get(BASE)).json()


async def chips_of(client: httpx.AsyncClient, question: str) -> tuple[int, Any]:
    r = await client.post("/api/v1/retrieve", json={"question": question})
    return r.status_code, (r.json().get("query_analysis") or {}).get("chips")


async def run(client: httpx.AsyncClient, ck: Checks) -> None:
    s = get_settings()
    raw_dir: Path = s.raw_pdf_dir
    md_dir: Path = s.md_git_repo_dir
    target_chip = target_pdf = target_md = None
    target_md_original = ""
    synthetic_md: Optional[Path] = None
    moved = False

    # ---------------- 0. 基线（取运行时的实际状态） ----------------
    case = "0. 基线"
    base = await stats(client)
    data = await doc_list(client)
    ok_rows = [x for x in data["documents"] if x["status"] == "ok" and len(x["pdfs"]) == 1]
    registered = {x["chip_model"] for x in data["documents"] if x["in_library"]}
    absent = next((c for c in ABSENT_CANDIDATES if c not in registered), None)
    ready = (not data["busy"] and not data["unrecognized_pdfs"] and ok_rows and absent
             and len(ok_rows) == len(data["documents"]))
    if not ck.add(case, "文件夹与库一致、当前无任务、存在可用于测试的芯片", ready,
                  "文档 {} 份，状态 {}".format(base[0], sorted({x["status"] for x in data["documents"]}))):
        return
    row = next((x for x in ok_rows if x["chip_model"] == "ESP32-C6"), ok_rows[0])
    target_chip, target_pdf = row["chip_model"], raw_dir / row["pdfs"][0]
    target_md = md_dir / (row["doc_id"] + ".md")
    ck.add(case, "基线：文档 / 父块 / 子块", base[0] > 0, "{}/{}/{}".format(*base))
    ck.add(case, "测试目标 {} 的 Markdown 就位".format(target_chip), target_md.exists())
    target_md_original = target_md.read_text(encoding="utf-8")
    synthetic_md = md_dir / (absent.lower() + "_errata.md")

    try:
        # ---------------- 1. 型号识别与问答 ----------------
        case = "1. 型号识别与已有芯片的问答"
        code, chips = await chips_of(client, QUESTION.format(absent))
        ck.add(case, "提问未登记型号 {} 返回 422".format(absent), code == 422, code)
        r = await client.post("/api/v1/ask/stream", json={"question": QUESTION.format(target_chip), "debug": False})
        body = r.text
        ck.add(case, "已有芯片 {} 的流式问答正常".format(target_chip),
               r.status_code == 200 and "event: delta" in body and "event: done" in body, r.status_code)
        r = await client.post("/api/v1/ask/stream", json={"question": QUESTION.format(absent), "debug": False})
        ck.add(case, "流式问答对未登记型号返回 422", r.status_code == 422, r.status_code)

        # ---------------- 2. 新型号入库 ----------------
        case = "2. 新型号入库（以模拟的解析产物代替 PDF 解析，验证之后的全部环节）"
        synthetic_md.write_text(SYNTHETIC_MD % (absent.lower() + "_errata", absent, "0" * 64),
                                encoding="utf-8", newline="\n")
        r = await client.post(BASE + "/sync")
        ck.add(case, "更新被受理，且没有待移除的文档", r.status_code == 202 and r.json().get("removing") == [],
               r.text[:100])
        if r.status_code == 202:
            task = await wait_task(client, r.json()["task"]["id"])
            actions = [(d["chip_model"], d["action"]) for d in task["result"].get("docs", [])]
            ck.add(case, "后台任务成功", task["status"] == "done" and task["result"].get("ok"), actions)
            ck.add(case, "新型号已入库", actions == [(absent, "created")], actions)
        now = await stats(client)
        ck.add(case, "文档数增加 1 份", now[0] == base[0] + 1, "{}/{}".format(base[0], now[0]))
        code, chips = await chips_of(client, QUESTION.format(absent))
        ck.add(case, "提问 {} 只检索该型号".format(absent), code == 200 and chips == [absent], chips)
        rows = {x["chip_model"]: x for x in (await doc_list(client))["documents"]}
        ck.add(case, "文档列表出现该型号", absent in rows, sorted(rows))

        # ---------------- 3. 更新会移除文件夹中没有 PDF 的文档 ----------------
        case = "3. 文件夹中没有 PDF 的文档会被移除"
        r = await client.post(BASE + "/sync")
        ck.add(case, "响应中列出待移除的型号", r.status_code == 202 and r.json().get("removing") == [absent],
               r.text[:100])
        if r.status_code == 202:
            task = await wait_task(client, r.json()["task"]["id"])
            actions = [(d["chip_model"], d["action"]) for d in task["result"].get("docs", [])]
            ck.add(case, "后台任务成功且结果为 removed", task["status"] == "done" and actions == [(absent, "removed")],
                   actions)
        now = await stats(client)
        ck.add(case, "库回到基线", now == base, "{}/{}/{}".format(*now))
        ck.add(case, "对应的 Markdown 已从仓库删除", not synthetic_md.exists())
        code, chips = await chips_of(client, QUESTION.format(absent))
        ck.add(case, "移除后提问该型号返回 422", code == 422, code)

        # ---------------- 4. 在文件夹中删除 PDF 后更新 ----------------
        case = "4. 在文件夹中删除 PDF 后更新"
        HOLD_DIR.mkdir(parents=True, exist_ok=True)
        held = HOLD_DIR / target_pdf.name
        os.replace(target_pdf, held)  # 模拟用户在文件夹中删除 / 移走 PDF
        moved = True
        rows = {x["chip_model"]: x for x in (await doc_list(client))["documents"]}
        ck.add(case, "列表提示 {} 的 PDF 已不存在".format(target_chip),
               rows.get(target_chip, {}).get("status") == "missing_pdf", rows.get(target_chip))
        r = await client.post(BASE + "/sync")
        ck.add(case, "响应中列出待移除的型号", r.status_code == 202 and r.json().get("removing") == [target_chip],
               r.text[:100])
        if r.status_code == 202:
            task = await wait_task(client, r.json()["task"]["id"])
            actions = [(d["chip_model"], d["action"]) for d in task["result"].get("docs", [])]
            ck.add(case, "后台任务成功且结果为 removed",
                   task["status"] == "done" and actions == [(target_chip, "removed")], actions)
        now = await stats(client)
        ck.add(case, "文档数减少 1 份、子块相应减少", now[0] == base[0] - 1 and now[2] < base[2],
               "{}/{}/{}".format(*now))
        ck.add(case, "对应的 Markdown 已从仓库删除", not target_md.exists())
        code, chips = await chips_of(client, QUESTION.format(target_chip))
        ck.add(case, "提问 {} 返回 422".format(target_chip), code == 422, code)

        # ---------------- 5. 把 PDF 放回文件夹后更新即恢复 ----------------
        case = "5. 把 PDF 放回文件夹后更新即恢复"
        os.replace(held, target_pdf)
        moved = False
        rows = {x["chip_model"]: x for x in (await doc_list(client))["documents"]}
        ck.add(case, "列表提示 {} 待入库".format(target_chip),
               rows.get(target_chip, {}).get("status") == "not_indexed", rows.get(target_chip))
        await update_and_wait(client, ck, case, "更新资料")
        ck.add(case, "重新解析出的 Markdown 与移除前逐字一致",
               target_md.exists() and target_md.read_text(encoding="utf-8") == target_md_original)
        now = await stats(client)
        ck.add(case, "库回到基线", now == base, "{}/{}/{}".format(*now))
        rows = (await doc_list(client))["documents"]
        ck.add(case, "文档列表全部为已入库", all(x["status"] == "ok" for x in rows),
               sorted({x["status"] for x in rows}))

        # ---------------- 6. 无法识别型号的文件会阻止更新 ----------------
        case = "6. 无法识别型号的文件会阻止更新（避免误删库中文档）"
        manual = raw_dir / "manual.pdf"
        shutil.copyfile(target_pdf, manual)
        data = await doc_list(client)
        ck.add(case, "列表列出无法识别的文件", data["unrecognized_pdfs"] == ["manual.pdf"],
               data["unrecognized_pdfs"])
        r = await client.post(BASE + "/sync")
        ck.add(case, "更新被拒绝（422）并说明原因", r.status_code == 422 and "manual.pdf" in r.text, r.text[:100])
        now = await stats(client)
        ck.add(case, "库没有发生变化", now == base, "{}/{}/{}".format(*now))
        manual.unlink()  # 清理测试生成的副本

        # ---------------- 7. 上传 / 删除接口已移除 ----------------
        case = "7. 网页上传与删除接口已移除"
        r = await client.post(BASE, params={"filename": "x.pdf"}, content=b"%PDF-1.4 x")
        ck.add(case, "POST /admin/documents（上传）不再提供", r.status_code == 405, r.status_code)
        r = await client.delete(BASE + "/esp32_errata")
        ck.add(case, "DELETE /admin/documents/{id} 不再提供", r.status_code in (404, 405), r.status_code)
        r = await client.get(BASE + "/check", params={"filename": "a.pdf"})
        ck.add(case, "GET /admin/documents/check 不再提供", r.status_code == 404, r.status_code)
        r = await client.get(BASE + "/tasks/not-exist")
        ck.add(case, "查询不存在的任务返回 404", r.status_code == 404, r.status_code)

        # ---------------- 8. 聊天页 ----------------
        case = "8. 聊天页"
        html = (await client.get("/ui/")).text
        ck.add(case, "面板只保留“更新资料”按钮，没有上传与删除入口",
               'id="docs-sync"' in html and "更新资料" in html and 'id="docs-panel" hidden' in html
               and 'type="file"' not in html and "docs-file" not in html
               and "btn-danger" not in html and ">删除<" not in html
               and "docs-reload" not in html and ">刷新<" not in html
               and "<th>状态</th>" not in html and "<th>勘误条目</th>" not in html)
        js = (await client.get("/ui/documents.js")).text
        ck.add(case, "面板脚本不再调用上传 / 删除 / 预检查接口",
               len(js) > 3000 and "/check" not in js and "'DELETE'" not in js and "/sync" in js, len(js))
        ck.add(case, "面板显示“文档数量”",
               'id="docs-count"' in html and "文档数量：" in js and "in_library" in js)
    finally:
        # 恢复基线：无论中途是否失败，都把文件放回原位，再更新一次使库与文件夹一致
        if moved and (HOLD_DIR / target_pdf.name).exists():
            os.replace(HOLD_DIR / target_pdf.name, target_pdf)
        (raw_dir / "manual.pdf").unlink(missing_ok=True)
        if synthetic_md is not None:
            synthetic_md.unlink(missing_ok=True)
        try:
            if await stats(client) != base or not target_pdf.exists():
                print(" 测试未正常结束，正在重新更新以恢复基线…")
                r = await client.post(BASE + "/sync")
                if r.status_code == 202:
                    await wait_task(client, r.json()["task"]["id"])
            now = await stats(client)
            ck.add("清理", "测试结束后库与文件夹回到基线", now == base and target_pdf.exists(),
                   "{}/{}/{}".format(*now))
        except Exception as exc:  # noqa: BLE001
            ck.add("清理", "恢复基线时出错，请手动检查 data/raw_pdfs", False, exc)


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
        base = "http://127.0.0.1:{}".format(args.port)
        print("已启动 uvicorn（pid={}），日志: {}".format(proc.pid, log_path))
    try:
        async with httpx.AsyncClient(base_url=base, timeout=60, trust_env=False) as client:
            await wait_healthy(client)
            await run(client, ck)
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
