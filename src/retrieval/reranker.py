"""第二阶段：阿里云百炼 Cross-Encoder 精排（SPEC §4.4）。

接口：POST DASHSCOPE_RERANK_URL
      {"model": RERANK_MODEL, "input": {"query", "documents"}, "parameters": {"top_n", "return_documents"}}
      → {"output": {"results": [{"index", "relevance_score"}, ...]}}
Query 与 RRF Top-15 子块逐对做 token 级交叉注意力打分，截取 Top-5。

优雅降级：网络异常 / 超时 / 非 2xx / 响应结构异常时不中断问答，改用 RRF 排序，
并将 RRF 分按理论最大值 2/(k+1) 归一化到 [0, 1] 作为 final_score，使置信度门控仍然有意义
（两路均排第 1 → 1.0；仅单路排第 1 → 0.5）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import httpx

from src.config import Settings, get_settings
from src.retrieval.hybrid_search import Candidate, rrf_max_score

log = logging.getLogger(__name__)


class RerankError(RuntimeError):
    pass


@dataclass
class RerankResult:
    candidates: list[Candidate]  # 按 final_score 降序的 Top-N
    fallback: bool
    error: Optional[str] = None
    latency_ms: float = 0.0
    tokens: int = 0


class DashScopeReranker:
    def __init__(self, settings: Optional[Settings] = None, url: Optional[str] = None,
                 max_retries: int = 1) -> None:
        self.s = settings or get_settings()
        self.url = url or self.s.dashscope_rerank_url
        self.max_retries = max_retries
        self.client = httpx.AsyncClient(
            timeout=self.s.rerank_timeout,
            headers={"Authorization": f"Bearer {self.s.dashscope_api_key.get_secret_value()}"},
        )

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> tuple[list[tuple[int, float]], int]:
        """返回 ([(文档下标, 相关性分数)] 降序, 消耗 token 数)。"""
        body = {
            "model": self.s.rerank_model,
            "input": {"query": query, "documents": list(documents)},
            "parameters": {"top_n": min(top_n, len(documents)), "return_documents": False},
        }
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self.client.post(self.url, json=body)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise RerankError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code != 200:
                    raise RerankError(f"HTTP {resp.status_code}: {resp.text[:200]}")  # 4xx 不重试
                data = resp.json()
                results = (data.get("output") or {}).get("results")
                if not isinstance(results, list) or not results:
                    raise RerankError(f"响应缺少 output.results: {str(data)[:200]}")
                pairs = [(int(r["index"]), float(r["relevance_score"])) for r in results]
                if any(not 0 <= i < len(documents) for i, _ in pairs):
                    raise RerankError("响应中文档下标越界")
                tokens = int((data.get("usage") or {}).get("total_tokens", 0) or 0)
                return sorted(pairs, key=lambda x: x[1], reverse=True), tokens
            except (httpx.HTTPError, RerankError, ValueError, KeyError) as exc:
                last_exc = exc
                retryable = isinstance(exc, httpx.TransportError) or (
                    isinstance(exc, RerankError) and str(exc).startswith(("HTTP 429", "HTTP 5")))
                if attempt < self.max_retries and retryable:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                break
        raise RerankError(f"{type(last_exc).__name__}: {last_exc}")

    async def close(self) -> None:
        await self.client.aclose()


async def rerank_candidates(reranker: DashScopeReranker, query: str, candidates: Sequence[Candidate],
                            top_n: int, rrf_k: int = 60) -> RerankResult:
    t0 = time.perf_counter()
    cands = list(candidates)
    if not cands:
        return RerankResult([], fallback=False)
    try:
        pairs, tokens = await reranker.rerank(query, [c.text for c in cands], top_n)
        out = []
        for idx, score in pairs[:top_n]:
            c = cands[idx]
            c.rerank_score = c.final_score = score
            out.append(c)
        return RerankResult(out, fallback=False, latency_ms=(time.perf_counter() - t0) * 1000, tokens=tokens)
    except RerankError as exc:
        log.warning("Rerank 调用失败，降级为 RRF 排序: %s", exc)
        max_rrf = rrf_max_score(2, rrf_k)
        ranked = sorted(cands, key=lambda c: c.rrf_score, reverse=True)[:top_n]
        for c in ranked:
            c.rerank_score = None
            c.final_score = round(min(c.rrf_score / max_rrf, 1.0), 6)
        return RerankResult(ranked, fallback=True, error=str(exc), latency_ms=(time.perf_counter() - t0) * 1000)
