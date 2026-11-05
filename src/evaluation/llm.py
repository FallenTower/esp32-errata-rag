"""评测用 LLM 调用封装：JSON / 文本两种模式，统一并发控制、重试与 token 计数。"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from openai import AsyncOpenAI

from src.config import Settings, get_settings

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


@dataclass
class LLMUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient:
    def __init__(self, settings: Optional[Settings] = None, concurrency: Optional[int] = 6) -> None:
        self.s = settings or get_settings()
        self.client = AsyncOpenAI(api_key=self.s.dashscope_api_key.get_secret_value(),
                                  base_url=self.s.dashscope_base_url, timeout=180, max_retries=3)
        self.sem = asyncio.Semaphore(concurrency) if concurrency else None
        self.usage = LLMUsage()

    async def _create(self, **kwargs: Any) -> Any:
        if self.sem is None:
            return await self.client.chat.completions.create(**kwargs)
        async with self.sem:
            return await self.client.chat.completions.create(**kwargs)

    def _account(self, resp: Any) -> None:
        self.usage.calls += 1
        if getattr(resp, "usage", None):
            self.usage.prompt_tokens += int(resp.usage.prompt_tokens or 0)
            self.usage.completion_tokens += int(resp.usage.completion_tokens or 0)

    async def text(self, messages: list[dict[str, str]], temperature: float = 0.1,
                   max_tokens: int = 1500) -> tuple[str, float]:
        """返回 (回答文本, 耗时 ms)。"""
        t0 = time.perf_counter()
        resp = await self._create(model=self.s.chat_model, messages=messages, temperature=temperature,
                                  max_tokens=max_tokens, extra_body={"enable_thinking": False})
        self._account(resp)
        return (resp.choices[0].message.content or "").strip(), (time.perf_counter() - t0) * 1000

    async def json(self, messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 2000,
                   retries: int = 2) -> dict[str, Any]:
        """JSON 模式调用；解析失败时附带错误提示重试。"""
        msgs = list(messages)
        last_err: Optional[Exception] = None
        for _ in range(retries + 1):
            resp = await self._create(model=self.s.chat_model, messages=msgs, temperature=temperature,
                                      max_tokens=max_tokens, response_format={"type": "json_object"},
                                      extra_body={"enable_thinking": False})
            self._account(resp)
            raw = (resp.choices[0].message.content or "").strip()
            try:
                data = json.loads(_FENCE_RE.sub("", raw))
                if not isinstance(data, dict):
                    raise ValueError("顶层不是 JSON 对象")
                return data
            except (json.JSONDecodeError, ValueError) as exc:
                last_err = exc
                msgs = list(messages) + [{"role": "assistant", "content": raw[:2000]},
                                         {"role": "user", "content": f"上次输出不是合法 JSON 对象（{exc}），请只输出合法 JSON。"}]
        raise ValueError(f"LLM 未返回合法 JSON: {last_err}")

    async def close(self) -> None:
        await self.client.close()
