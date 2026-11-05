"""四组消融实验系统（统一接口：setup / run(item) -> SystemOutput / teardown）。

Baseline 0 (Closed-Book LLM)  : 不检索，CHAT_MODEL 凭参数化记忆闭卷作答。
Exp 1 (Naive RAG)             : 临时集合 eval_naive_temp；Markdown 去除版本矩阵展开索引后按 500 字符定长切分
                                （overlap 50，无父子块、无表格行展开），单路 Dense Top-5，无芯片过滤 / BM25 / 精排；
                                通用 RAG Prompt。每个定长块按字符重叠度映射到“主归属勘误条目”用于检索指标。
Exp 2 (Hybrid + RRF)          : errata_children 父子块索引，Dense + BM25 + RRF，关闭 chip_model 过滤与 Cross-Encoder，
                                RRF 子块按父块去重取 Top-5 父块；生成使用本系统强约束 Prompt，无置信度门控。
Exp 3 (Full System)           : QAService.ask(use_cache=False)，完整管线（硬过滤 + 混合召回 + RRF + 精排 + <0.40 门控）。
所有组均不经过语义缓存。
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from qdrant_client import models
from sqlalchemy import select

from src.config import Settings, get_settings
from src.db import postgres as pg
from src.db import qdrant_client as qd
from src.evaluation.llm import LLMClient
from src.ingestion.chunker import _ERRATA_H2_RE
from src.ingestion.docling_parser import INDEX_TAG, PAGE_MARK_RE, read_doc_meta
from src.ingestion.git_ops_pipeline import MarkdownGitRepo
from src.ingestion.metadata_extractor import CHIP_REVISION_ID, SUMMARY_MATRIX_ID, ChapterKind, classify_chapter, normalize_errata_code
from src.ingestion.vectorizer import DenseEmbedder
from src.retrieval.generator import ContextParent, GenerationStats, build_messages
from src.retrieval.qa_service import QAService

SYSTEM_LABELS = {
    "baseline0": "Baseline 0 (Closed-Book LLM)",
    "exp1": "Exp 1 (Naive RAG)",
    "exp2": "Exp 2 (Hybrid + RRF, No Filter & No Rerank)",
    "exp3": "Exp 3 (Full System)",
}
NAIVE_COLLECTION = "eval_naive_temp"
NAIVE_CHUNK_SIZE = 500
NAIVE_OVERLAP = 50

CLOSED_BOOK_SYSTEM = (
    "你是熟悉乐鑫 ESP32 全系列芯片的嵌入式硬件专家。请仅凭你已掌握的知识回答用户关于芯片勘误（Errata）的问题，"
    "用简体中文简洁作答，尽量给出受影响的晶圆版本、故障机理与规避方法；若你不确定或认为该芯片不存在此问题，请明确说明。"
)
NAIVE_SYSTEM = (
    "你是芯片技术支持助手。请仅根据给定的参考资料回答用户问题，用简体中文作答；"
    "如果参考资料中没有相关信息，请直接回答“资料中未找到相关信息”。"
)


@dataclass
class RetrievedUnit:
    unit_id: str
    parent_id: Optional[str]  # 归属父块（Naive 为定长块的主归属条目）
    chip_model: str
    score: float


@dataclass
class SystemOutput:
    answer: str
    retrieved: list[RetrievedUnit]
    contexts: list[str]  # 实际送入 LLM 的上下文（忠实度依据）
    latency_ms: float
    retrieval_ms: Optional[float] = None
    refused_by_gate: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


async def fetch_parent_contents(parent_ids: Sequence[str]) -> dict[str, Any]:
    if not parent_ids:
        return {}
    async with pg.get_sessionmaker()() as session:
        rows = (await session.execute(
            select(pg.ParentChunk).where(pg.ParentChunk.parent_id.in_(list(parent_ids))))).scalars().all()
    return {r.parent_id: r for r in rows}


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


# =============================================================================
# Baseline 0
# =============================================================================
class ClosedBookSystem:
    name = "baseline0"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def setup(self) -> None: ...

    async def teardown(self) -> None: ...

    async def run(self, item: dict[str, Any]) -> SystemOutput:
        t0 = time.perf_counter()
        answer, _ = await self.llm.text([{"role": "system", "content": CLOSED_BOOK_SYSTEM},
                                         {"role": "user", "content": item["question"]}])
        return SystemOutput(answer=answer, retrieved=[], contexts=[], latency_ms=_ms(t0))


# =============================================================================
# Exp 1：Naive RAG
# =============================================================================
@dataclass
class NaiveChunk:
    chunk_id: int
    doc_id: str
    chip_model: str
    text: str
    primary_parent_id: Optional[str]


def naive_corpus(markdown: str) -> tuple[str, list[tuple[int, int, Optional[str]]], dict[str, Any]]:
    """去除元数据 / 页码注释 / 版本矩阵展开索引，返回 (纯文本, 字符区间→归属父块, meta)。"""
    meta = read_doc_meta(markdown)
    doc_id = meta["doc_id"]
    owner: Optional[str] = None
    chapter = ChapterKind.OTHER
    parts: list[str] = []
    spans: list[tuple[int, int, Optional[str]]] = []
    pos = 0
    prev_blank = True
    for line in markdown.split("\n")[1:]:
        s = line.strip()
        if PAGE_MARK_RE.match(s) or INDEX_TAG in s or s.startswith("**版本矩阵行级展开索引**"):
            continue
        if line.startswith("# "):
            chapter = classify_chapter(line[2:])
            owner = {ChapterKind.SUMMARY: f"{doc_id}#{SUMMARY_MATRIX_ID}",
                     ChapterKind.CHIP_REVISION: f"{doc_id}#{CHIP_REVISION_ID}"}.get(chapter)
        elif line.startswith("## ") and chapter == ChapterKind.ERRATA and (m := _ERRATA_H2_RE.match(line)):
            owner = f"{doc_id}#{normalize_errata_code(m['code']) if m['code'] else m['section']}"
        if not s:
            if prev_blank:
                continue
            prev_blank = True
        else:
            prev_blank = False
        text = line + "\n"
        parts.append(text)
        spans.append((pos, pos + len(text), owner))
        pos += len(text)
    return "".join(parts), spans, meta


def naive_chunks(markdown: str, start_id: int) -> list[NaiveChunk]:
    text, spans, meta = naive_corpus(markdown)
    chunks: list[NaiveChunk] = []
    step = NAIVE_CHUNK_SIZE - NAIVE_OVERLAP
    for start in range(0, max(len(text) - NAIVE_OVERLAP, 1), step):
        end = min(start + NAIVE_CHUNK_SIZE, len(text))
        piece = text[start:end]
        if len(piece.strip()) < 20:
            continue
        overlap: Counter[Optional[str]] = Counter()
        for s, e, own in spans:
            if e > start and s < end:
                overlap[own] += min(e, end) - max(s, start)
        primary = overlap.most_common(1)[0][0] if overlap else None
        chunks.append(NaiveChunk(start_id + len(chunks), meta["doc_id"], meta["chip_model"], piece, primary))
    return chunks


class NaiveRAGSystem:
    name = "exp1"

    def __init__(self, llm: LLMClient, embedder: DenseEmbedder, settings: Optional[Settings] = None,
                 keep_index: bool = False) -> None:
        self.s = settings or get_settings()
        self.llm, self.embedder, self.keep_index = llm, embedder, keep_index
        self.repo = MarkdownGitRepo(self.s.md_git_repo_dir)
        self.n_chunks = 0

    def build_chunks(self) -> list[NaiveChunk]:
        chunks: list[NaiveChunk] = []
        for path in self.repo.list_errata_files():
            chunks.extend(naive_chunks(self.repo.read_file(path), len(chunks)))
        return chunks

    async def setup(self) -> None:
        chunks = self.build_chunks()
        self.n_chunks = len(chunks)
        client = qd.get_qdrant_client()
        if await client.collection_exists(NAIVE_COLLECTION):
            if await qd.count_points(NAIVE_COLLECTION) == len(chunks):
                return  # 断点续跑：复用已建好的临时索引
            await client.delete_collection(NAIVE_COLLECTION)
        await client.create_collection(NAIVE_COLLECTION, vectors_config={
            qd.DENSE_VECTOR_NAME: models.VectorParams(size=self.s.embedding_dim, distance=models.Distance.COSINE)})
        vectors = await self.embedder.embed([c.text for c in chunks])
        points = [models.PointStruct(id=c.chunk_id, vector={qd.DENSE_VECTOR_NAME: v},
                                     payload={"doc_id": c.doc_id, "chip_model": c.chip_model, "text": c.text,
                                              "primary_parent_id": c.primary_parent_id})
                  for c, v in zip(chunks, vectors)]
        for i in range(0, len(points), 64):
            await client.upsert(NAIVE_COLLECTION, points=points[i:i + 64], wait=True)

    async def teardown(self) -> None:
        client = qd.get_qdrant_client()
        if not self.keep_index and await client.collection_exists(NAIVE_COLLECTION):
            await client.delete_collection(NAIVE_COLLECTION)

    async def run(self, item: dict[str, Any]) -> SystemOutput:
        t0 = time.perf_counter()
        vec = (await self.embedder.embed([item["question"]]))[0]
        res = await qd.get_qdrant_client().query_points(NAIVE_COLLECTION, query=vec, using=qd.DENSE_VECTOR_NAME,
                                                        limit=5, with_payload=True)
        retrieval_ms = _ms(t0)
        pts = res.points
        refs = "\n\n".join(f"[{i}] {p.payload['text']}" for i, p in enumerate(pts, start=1))
        answer, _ = await self.llm.text([{"role": "system", "content": NAIVE_SYSTEM},
                                         {"role": "user", "content": f"参考资料：\n{refs}\n\n问题：{item['question']}"}])
        return SystemOutput(
            answer=answer,
            retrieved=[RetrievedUnit(f"naive:{p.id}", p.payload.get("primary_parent_id"), p.payload["chip_model"],
                                     float(p.score)) for p in pts],
            contexts=[p.payload["text"] for p in pts], latency_ms=_ms(t0), retrieval_ms=retrieval_ms)


# =============================================================================
# Exp 2：Hybrid + RRF（无芯片过滤、无精排、无门控）
# =============================================================================
class HybridNoFilterSystem:
    name = "exp2"

    def __init__(self, qa: QAService) -> None:
        self.qa = qa

    async def setup(self) -> None: ...

    async def teardown(self) -> None: ...

    async def run(self, item: dict[str, Any]) -> SystemOutput:
        t0 = time.perf_counter()
        analysis = self.qa.analyzer.analyze(item["question"])
        search = await self.qa.searcher.search(analysis, use_chip_filter=False)
        order: dict[str, float] = {}
        for c in search.candidates:  # RRF 降序，按父块去重取 Top-5
            if c.parent_id not in order:
                order[c.parent_id] = c.rrf_score
            if len(order) == 5:
                break
        rows = await fetch_parent_contents(list(order))
        parents = [ContextParent(pid, rows[pid].chip_model, rows[pid].errata_id, rows[pid].module,
                                 rows[pid].page_num, rows[pid].content, score)
                   for pid, score in order.items() if pid in rows]
        retrieval_ms = _ms(t0)
        stats = GenerationStats()
        answer = "".join([piece async for piece in self.qa.generator.stream(
            build_messages(analysis.question, analysis, parents), stats)])
        return SystemOutput(
            answer=answer,
            retrieved=[RetrievedUnit(p.parent_id, p.parent_id, p.chip_model, p.score) for p in parents],
            contexts=[p.content for p in parents], latency_ms=_ms(t0), retrieval_ms=retrieval_ms)


# =============================================================================
# Exp 3：Full System
# =============================================================================
class FullSystem:
    name = "exp3"

    def __init__(self, qa: QAService) -> None:
        self.qa = qa

    async def setup(self) -> None: ...

    async def teardown(self) -> None: ...

    async def run(self, item: dict[str, Any]) -> SystemOutput:
        t0 = time.perf_counter()
        res = await self.qa.ask(item["question"], use_cache=False)  # 强制绕过两级语义缓存
        latency = _ms(t0)
        if res.get("cached"):
            raise RuntimeError("消融实验中出现缓存命中，违反 use_cache=False 纪律")
        retrieval = res.get("retrieval", {})
        parents = retrieval.get("parents", [])
        t = retrieval.get("timings", {})
        retrieval_ms = sum(t.get(k, 0) for k in ("hybrid_search_ms", "rerank_ms", "pg_fetch_ms")) \
            + res.get("timings", {}).get("embed_ms", 0)
        refused = bool(res.get("refused"))
        contexts: list[str] = []
        if not refused:
            used = [c["parent_id"] for c in res.get("citations", [])]
            rows = await fetch_parent_contents(used)
            contexts = [rows[pid].content for pid in used if pid in rows]
        return SystemOutput(
            answer=res.get("answer", ""),
            retrieved=[RetrievedUnit(p["parent_id"], p["parent_id"], p["chip_model"], float(p["score"]))
                       for p in parents],
            contexts=contexts, latency_ms=latency, retrieval_ms=retrieval_ms, refused_by_gate=refused,
            extra={"top_score": res.get("top_score"), "rerank_fallback": res.get("rerank_fallback"),
                   "citation_check": (res.get("citation_check") or {}).get("ok")})
