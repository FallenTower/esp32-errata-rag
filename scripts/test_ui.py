"""聊天 UI 端到端测试：静态页 / markdown 资源 / debug 开关 / 默认关缓存。

默认自动启动 uvicorn（127.0.0.1:8766），测试结束后优雅关闭；也可用 --base-url 指向已运行的服务。
    python scripts/test_ui.py
    python scripts/test_ui.py --base-url http://127.0.0.1:8000

前置：PG / Qdrant 正常、数据已入库。退出码 0 = 全部通过。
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

QUESTION = "ESP32-S3 的 SAR ADC2 数字控制器（DMA）能正常使用吗？哪些晶圆版本受影响，应该如何规避？"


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
        print("\n" + "=" * 96)
        print(" 聊天 UI 端到端测试报告")
        print("=" * 96)
        case = None
        for c, name, ok, detail in self.rows:
            if c != case:
                print(f"\n {c}")
                case = c
            print(f"   {'✅' if ok else '❌'} {name}  {detail}")
        passed = sum(r[2] for r in self.rows)
        print("\n" + "=" * 96)
        print(f" 结果: {'ALL PASSED' if self.ok else 'FAILED'} ({passed}/{len(self.rows)})\n")


async def sse_ask(client: httpx.AsyncClient, payload: dict[str, Any]) -> dict[str, Any]:
    events: list[tuple[str, dict]] = []
    async with client.stream("POST", "/api/v1/ask/stream", json=payload) as resp:
        status = resp.status_code
        ev_type, data_lines = None, []
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif line == "" and ev_type:
                events.append((ev_type, json.loads("\n".join(data_lines))))
                ev_type, data_lines = None, []
    return {
        "status": status,
        "types": [e[0] for e in events],
        "events": events,
        "done": next((e[1] for e in events if e[0] == "done"), {}),
        "answer": "".join(e[1].get("content", "") for e in events if e[0] == "delta"),
    }


def start_server(port: int) -> tuple[subprocess.Popen, Path]:
    log_path = ROOT / ".cache" / "test_ui_server.log"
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


async def run(client: httpx.AsyncClient, ck: Checks) -> None:
    case = "1. 静态页与资源"
    r = await client.get("/ui/", follow_redirects=False)
    html = r.text
    ck.add(case, "GET /ui/ 返回 200", r.status_code == 200, r.status_code)
    ck.add(case, "页面仅含输入框 + 回答区的结构", 'id="question"' in html and 'id="messages"' in html
           and 'id="debug-panel"' in html, "输入框 / 消息区 / Debug 面板")
    ck.add(case, "markdown 渲染与消毒脚本已引入",
           'vendor/marked.min.js' in html and 'vendor/purify.min.js' in html
           and 'DOMPurify.sanitize(marked.parse' in html, "本地 vendor")
    ck.add(case, "Debug 默认隐藏", 'id="debug-panel" hidden' in html)
    r = await client.get("/", follow_redirects=False)
    ck.add(case, "GET / 重定向到 /ui/", r.status_code in (302, 307) and r.headers.get("location") == "/ui/",
           f"{r.status_code} → {r.headers.get('location')}")
    for name in ("marked.min.js", "purify.min.js"):
        rr = await client.get(f"/ui/vendor/{name}")
        ck.add(case, f"GET /ui/vendor/{name}", rr.status_code == 200 and len(rr.content) > 10000,
               f"{rr.status_code}, {len(rr.content)} bytes")

    case = "2. debug=false：只有正文事件"
    res = await sse_ask(client, {"question": QUESTION, "use_cache": False, "debug": False})
    ck.add(case, "HTTP 200", res["status"] == 200, res["status"])
    ck.add(case, "无 meta / retrieval 调试事件",
           "meta" not in res["types"] and "retrieval" not in res["types"], res["types"][:6])
    ck.add(case, "仍有 delta 正文流与 done",
           res["types"].count("delta") >= 1 and res["types"][-1] == "done" and bool(res["answer"]),
           f"delta {res['types'].count('delta')} 个，答案 {len(res['answer'])} 字")
    ck.add(case, "done.answer 与 delta 拼接一致", res["done"].get("answer") == res["answer"])
    ck.add(case, "use_cache=false → done.cached=false", res["done"].get("cached") is False,
           res["done"].get("cached"))

    case = "3. debug=true：保留完整调试事件"
    res = await sse_ask(client, {"question": QUESTION, "use_cache": False, "debug": True})
    ck.add(case, "事件序列 meta → retrieval → delta… → done",
           res["types"][:2] == ["meta", "retrieval"] and res["types"][-1] == "done", res["types"][:4])

    case = "4. 向后兼容"
    r = await client.post("/api/v1/ask", json={"question": QUESTION, "use_cache": False})
    body = r.json()
    ck.add(case, "非流式 /ask 仍返回 meta / retrieval",
           r.status_code == 200 and "meta" in body and "retrieval" in body and "answer" in body,
           list(body)[:6])
    res = await sse_ask(client, {"question": QUESTION, "use_cache": False})
    ck.add(case, "SSE 不传 debug 时仍默认输出调试事件（Swagger 兼容）",
           "meta" in res["types"] and "retrieval" in res["types"], res["types"][:4])


async def main(args: argparse.Namespace) -> int:
    ck = Checks()
    proc: Optional[subprocess.Popen] = None
    base = args.base_url
    if not base:
        proc, log_path = start_server(args.port)
        base = f"http://127.0.0.1:{args.port}"
        print(f"已启动 uvicorn（pid={proc.pid}），日志: {log_path}")
    try:
        async with httpx.AsyncClient(base_url=base, timeout=180, trust_env=False) as client:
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
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
    ck.print()
    return 0 if ck.ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None, help="连接已运行的服务；为空则自动启动 uvicorn")
    ap.add_argument("--port", type=int, default=8766)
    sys.exit(asyncio.run(main(ap.parse_args())))
