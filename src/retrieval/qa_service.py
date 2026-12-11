"""问答编排服务（SPEC §4 全链路）。

查询分析 → L1 精确缓存 → 查询向量 → L2 双校验语义缓存 → 混合召回 + RRF Top-15
→ Cross-Encoder 精排 Top-5（异常降级 RRF）→ 置信度门控 → 父块回表 PostgreSQL
→ CHAT_MODEL 流式生成 → 锚点后校验 → 异步写入语义缓存

对外输出统一的事件流 (QAEvent)：
  meta      查询分析结果 / 缓存命中情况（debug=False 时不输出）
  retrieval 召回与精排明细（缓存命中时不出现；debug=False 时不输出）
  delta     答案增量文本
  done      完整答案、引用、锚点校验、耗时与 token 统计
  error     异常
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from sqlalchemy import select

from src.config import Settings, get_settings
from src.db import postgres as pg
from src.ingestion.vectorizer import BM25SparseEncoder, DenseEmbedder
from src.retrieval.generator import (
    AnswerGenerator,
    ContextParent,
    GenerationStats,
    build_messages,
    citation_footer,
    passes_gate,
    refusal_message,
    validate_citations,
)
from src.retrieval.hybrid_search import Candidate, HybridSearcher, SearchResult
from src.retrieval.query_analyzer import QueryAnalysis, QueryAnalyzer
from src.retrieval.reranker import DashScopeReranker, RerankResult, rerank_candidates
from src.retrieval.semantic_cache import CachedAnswer, SemanticCache

log = logging.getLogger(__name__)


@dataclass
class QAEvent:
    type: str
    data: dict[str, Any]


@dataclass
class RetrievalOutcome:
    analysis: QueryAnalysis
    query_vector: list[float]
    search: SearchResult
    rerank: RerankResult
    parents: list[ContextParent]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def top_score(self) -> Optional[float]:
        return self.rerank.candidates[0].final_score if self.rerank.candidates else None

    def to_dict(self, with_text: bool = False) -> dict[str, Any]:
        return {
            "rrf_candidates": [c.to_dict(with_text) for c in self.search.candidates],
            "reranked": [c.to_dict(with_text) for c in self.rerank.candidates],
            "parents": [p.citation() for p in self.parents],
            "dense_hits": self.search.dense_hits,
            "sparse_hits": self.search.sparse_hits,
            "rerank_fallback": self.rerank.fallback,
            "rerank_error": self.rerank.error,
            "top_score": self.top_score,
            "timings": {k: round(v, 1) for k, v in self.timings.items()},
        }


def _ms(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 1)


class QAService:
    def __init__(self, settings: Optional[Settings] = None, reranker: Optional[DashScopeReranker] = None) -> None:
        self.s = settings or get_settings()
        self.analyzer = QueryAnalyzer()
        self.embedder = DenseEmbedder(self.s)
        self.sparse = BM25SparseEncoder(self.s)
        self.searcher = HybridSearcher(self.s, self.embedder, self.sparse)
        self.reranker = reranker or DashScopeReranker(self.s)
        self.cache = SemanticCache(self.s)
        self.generator = AnswerGenerator(self.s)

    async def close(self) -> None:
        await self.cache.drain()
        await self.reranker.close()
        await self.generator.close()
        await self.embedder.close()

    # ---------------- 检索 ----------------
    async def fetch_parents(self, reranked: Sequence[Candidate]) -> list[ContextParent]:
        """Top-5 子块 → 去重 parent_id（保持精排顺序，父块分取其子块最高分）→ 回表拉取完整父块。"""
        order: dict[str, float] = {}
        for c in reranked:
            order[c.parent_id] = max(order.get(c.parent_id, float("-inf")), c.final_score)
        if not order:
            return []
        async with pg.get_sessionmaker()() as session:
            rows = (await session.execute(
                select(pg.ParentChunk).where(pg.ParentChunk.parent_id.in_(list(order))))).scalars().all()
        by_id = {r.parent_id: r for r in rows}
        return [
            ContextParent(parent_id=pid, chip_model=by_id[pid].chip_model, errata_id=by_id[pid].errata_id,
                          module=by_id[pid].module, page_num=by_id[pid].page_num, content=by_id[pid].content,
                          score=score)
            for pid, score in sorted(order.items(), key=lambda x: x[1], reverse=True) if pid in by_id
        ]

    async def retrieve(self, analysis: QueryAnalysis, query_vector: Optional[list[float]] = None) -> RetrievalOutcome:
        timings: dict[str, float] = {}
        if query_vector is None:
            t = time.perf_counter()
            query_vector = await self.searcher.embed_query(analysis)
            timings["embed_ms"] = _ms(t)
        t = time.perf_counter()
        search = await self.searcher.search(analysis, query_vector)
        timings["hybrid_search_ms"] = _ms(t)
        t = time.perf_counter()
        rr = await rerank_candidates(self.reranker, analysis.normalized, search.candidates,
                                     self.s.rerank_top_n, self.s.rrf_k)
        timings["rerank_ms"] = _ms(t)
        t = time.perf_counter()
        parents = await self.fetch_parents(rr.candidates)
        timings["pg_fetch_ms"] = _ms(t)
        return RetrievalOutcome(analysis, query_vector, search, rr, parents, timings)

    # ---------------- 问答 ----------------
    def _cached_events(self, hit: CachedAnswer, analysis: QueryAnalysis, t0: float,
                       debug: bool = True) -> list[QAEvent]:
        events: list[QAEvent] = []
        if debug:
            events.append(QAEvent("meta", {"query_analysis": analysis.to_dict(), "cache": hit.to_dict()}))
        events.extend([
            QAEvent("delta", {"content": hit.answer}),
            QAEvent("done", {"answer": hit.answer, "refused": False, "cached": True, "cache": hit.to_dict(),
                             "citations": hit.citations, "timings": {"total_ms": _ms(t0)}}),
        ])
        return events

    async def ask_stream(self, question: str, chip_models: Optional[Sequence[str]] = None,
                         use_cache: bool = True, debug: bool = True) -> AsyncIterator[QAEvent]:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        await self.analyzer.refresh()  # 已登记型号以文档表为准：页面增删文档后立即生效
        analysis = self.analyzer.analyze(question, chip_models)
        timings["analyze_ms"] = _ms(t0)

        # L1：精确命中，无需任何模型调用
        if use_cache and (hit := await self.cache.l1_get(analysis)):
            for ev in self._cached_events(hit, analysis, t0, debug):
                yield ev
            return

        t = time.perf_counter()
        vector = await self.searcher.embed_query(analysis)
        timings["embed_ms"] = _ms(t)

        # L2：语义近邻 + 芯片集合双重校验
        if use_cache:
            t = time.perf_counter()
            hit = await self.cache.l2_get(analysis, vector)
            timings["cache_l2_ms"] = _ms(t)
            if hit:
                for ev in self._cached_events(hit, analysis, t0, debug):
                    yield ev
                return

        if debug:
            yield QAEvent("meta", {"query_analysis": analysis.to_dict(),
                                   "cache": {"level": "miss" if use_cache else "off"}})
        outcome = await self.retrieve(analysis, vector)
        timings.update(outcome.timings)
        if debug:
            yield QAEvent("retrieval", outcome.to_dict())

        threshold = self.s.confidence_threshold
        if not passes_gate(outcome.top_score, threshold):
            msg = refusal_message(analysis, outcome.top_score, threshold)
            yield QAEvent("delta", {"content": msg})
            timings["total_ms"] = _ms(t0)
            yield QAEvent("done", {"answer": msg, "refused": True, "cached": False, "citations": [],
                                   "top_score": outcome.top_score, "threshold": threshold,
                                   "rerank_fallback": outcome.rerank.fallback, "timings": timings})
            return

        # 上下文降噪：仅保留精排分达标的父块（至少保留 Top-1），避免弱相关条目诱导模型误引
        context = [p for p in outcome.parents if p.score >= self.s.context_min_score] or outcome.parents[:1]
        stats = GenerationStats()
        parts: list[str] = []
        async for piece in self.generator.stream(build_messages(analysis.question, analysis, context), stats):
            parts.append(piece)
            yield QAEvent("delta", {"content": piece})
        answer = "".join(parts)

        report = validate_citations(answer, context, analysis.chips)
        if report.valid_count == 0:  # 模型未给出任何有效锚点：追加参考来源脚注兜底
            footer = citation_footer(context)
            answer += footer
            yield QAEvent("delta", {"content": footer})
            report = validate_citations(answer, context, analysis.chips)
            report.footer_appended = True

        citations = [p.citation() for p in context]
        if use_cache and report.ok:
            self.cache.put_async(analysis, vector, answer, citations)
        timings.update({"llm_first_token_ms": round(stats.first_token_ms or 0, 1),
                        "llm_total_ms": round(stats.total_ms, 1), "total_ms": _ms(t0)})
        yield QAEvent("done", {
            "answer": answer, "refused": False, "cached": False, "citations": citations,
            "citation_check": report.to_dict(), "top_score": outcome.top_score, "threshold": threshold,
            "rerank_fallback": outcome.rerank.fallback, "cache_written": bool(use_cache and report.ok),
            "usage": {"prompt_tokens": stats.prompt_tokens, "completion_tokens": stats.completion_tokens,
                      "rerank_tokens": outcome.rerank.tokens},
            "timings": timings,
        })

    async def ask(self, question: str, chip_models: Optional[Sequence[str]] = None,
                  use_cache: bool = True) -> dict[str, Any]:
        """非流式：聚合事件流为单个结果。"""
        result: dict[str, Any] = {}
        async for ev in self.ask_stream(question, chip_models, use_cache, debug=True):
            if ev.type in ("meta", "retrieval"):
                result[ev.type] = ev.data
            elif ev.type == "done":
                result.update(ev.data)
        return result
