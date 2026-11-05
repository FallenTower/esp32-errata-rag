"""第一阶段：Metadata 硬隔离 + Dense / BM25 双路召回 + 本地 RRF 初筛（SPEC §4.3）。

- 硬隔离：两路检索都带 Filter(must=[FieldCondition(chip_model, MatchAny(target_chips))])，
  在 Qdrant 内核层面杜绝跨型号串台（chip_model 为 tenant 级 payload 索引）。
- Dense 路：EMBEDDING_MODEL 查询向量，余弦相似度 Top-20。
- Sparse 路：BM25（与入库同一分词器），精确命中寄存器名 / 十六进制地址 / 勘误编号，Top-20。
- RRF：score(d) = Σ_i 1 / (k + rank_i(d))，k = 60，rank 从 1 开始；取 Top-15 交给精排。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

from qdrant_client import models

from src.config import Settings, get_settings
from src.db import qdrant_client as qd
from src.ingestion.vectorizer import BM25SparseEncoder, DenseEmbedder
from src.retrieval.query_analyzer import QueryAnalysis


@dataclass
class Candidate:
    point_id: str
    parent_id: str
    chip_model: str
    doc_id: str
    errata_id: str
    module: Optional[str]
    page_num: Optional[int]
    text: str
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0  # 精排分；精排降级时为归一化 RRF 分

    def to_dict(self, with_text: bool = False) -> dict:
        d = asdict(self)
        if not with_text:
            d["text"] = self.text[:120]
        return d


@dataclass
class SearchResult:
    candidates: list[Candidate]  # RRF Top-N
    dense_hits: int
    sparse_hits: int
    timings: dict[str, float] = field(default_factory=dict)


def chip_filter(chips: Sequence[str]) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="chip_model", match=models.MatchAny(any=list(chips)))])


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """倒数排序融合：输入若干路按相关性降序排列的 id 列表。"""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return scores


def rrf_max_score(n_routes: int = 2, k: int = 60) -> float:
    """某候选在所有路都排第 1 时的理论最高 RRF 分，用于降级时归一化到 [0, 1]。"""
    return n_routes / (k + 1)


class HybridSearcher:
    def __init__(self, settings: Optional[Settings] = None, embedder: Optional[DenseEmbedder] = None,
                 sparse: Optional[BM25SparseEncoder] = None) -> None:
        self.s = settings or get_settings()
        self.embedder = embedder or DenseEmbedder(self.s)
        self.sparse = sparse or BM25SparseEncoder(self.s)

    async def embed_query(self, analysis: QueryAnalysis) -> list[float]:
        return (await self.embedder.embed([analysis.dense_text]))[0]

    async def search(self, analysis: QueryAnalysis, query_vector: Optional[list[float]] = None,
                     use_chip_filter: bool = True) -> SearchResult:
        """use_chip_filter=False 仅用于消融实验（关闭 Metadata 硬隔离）。"""
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        if query_vector is None:
            query_vector = await self.embed_query(analysis)
            timings["embed_ms"] = (time.perf_counter() - t0) * 1000

        client, name = qd.get_qdrant_client(), self.s.qdrant_children_collection
        flt = chip_filter(analysis.chips) if use_chip_filter else None
        sparse_vec = self.sparse.encode_query(analysis.sparse_text)
        t1 = time.perf_counter()
        dense_req = client.query_points(name, query=query_vector, using=qd.DENSE_VECTOR_NAME, query_filter=flt,
                                        limit=self.s.dense_top_k, with_payload=True)
        if sparse_vec.indices:
            sparse_req = client.query_points(name, query=sparse_vec, using=qd.SPARSE_VECTOR_NAME, query_filter=flt,
                                             limit=self.s.sparse_top_k, with_payload=True)
            dense_res, sparse_res = await asyncio.gather(dense_req, sparse_req)
            sparse_points = sparse_res.points
        else:
            dense_res, sparse_points = await dense_req, []
        timings["qdrant_ms"] = (time.perf_counter() - t1) * 1000

        pool: dict[str, Candidate] = {}

        def _cand(p: models.ScoredPoint) -> Candidate:
            pid = str(p.id)
            if pid not in pool:
                pl = p.payload or {}
                pool[pid] = Candidate(point_id=pid, parent_id=pl["parent_id"], chip_model=pl["chip_model"],
                                      doc_id=pl["doc_id"], errata_id=pl["errata_id"], module=pl.get("module"),
                                      page_num=pl.get("page_num"), text=pl.get("text", ""))
            return pool[pid]

        for rank, p in enumerate(dense_res.points, start=1):
            c = _cand(p)
            c.dense_rank, c.dense_score = rank, float(p.score)
        for rank, p in enumerate(sparse_points, start=1):
            c = _cand(p)
            c.sparse_rank, c.sparse_score = rank, float(p.score)

        fused = rrf_fuse([[str(p.id) for p in dense_res.points], [str(p.id) for p in sparse_points]], self.s.rrf_k)
        for pid, score in fused.items():
            pool[pid].rrf_score = score
        ranked = sorted(pool.values(), key=lambda c: c.rrf_score, reverse=True)[: self.s.rrf_top_n]
        timings["search_total_ms"] = (time.perf_counter() - t0) * 1000
        return SearchResult(ranked, len(dense_res.points), len(sparse_points), timings)
