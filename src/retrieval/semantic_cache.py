"""双重校验语义缓存：进程内 TTLCache (L1) + Qdrant query_cache 集合 (L2)（SPEC §1.4 / §4.2）。

L1  键 = (规范化问题去标点小写, 目标芯片集合)；命中时无需 Embedding 调用。
    命中后再用 point id 到 Qdrant 确认条目仍存在——GitOps 同步（可能在另一个进程）按芯片清理
    query_cache 后，L1 中的旧答案随之失效，避免跨进程脏读。
L2  查询向量近邻检索，双重校验：
      ① 余弦相似度 > CACHE_SIMILARITY_THRESHOLD (0.94)
      ② payload.chip_model（排序后的芯片列表）与本次查询目标芯片集合完全相等
    同一问题指定不同芯片时，即使相似度≈1.0 也不会命中，杜绝跨型号答案复用。
写入：生成完成后异步落盘（不阻塞响应），仅缓存锚点校验通过的答案；条目带 created_at 用于 TTL。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from cachetools import TTLCache

from src.config import Settings, get_settings
from src.db import qdrant_client as qd
from src.retrieval.query_analyzer import QueryAnalysis

log = logging.getLogger(__name__)

CACHE_NAMESPACE = uuid.UUID("2b8f0c3e-7d41-4f6a-9e15-c4a3d2b1e0f9")


@dataclass
class CachedAnswer:
    answer: str
    citations: list[dict[str, Any]]
    chip_models: list[str]
    query: str
    created_at: int
    level: str  # l1 | l2
    point_id: str
    similarity: Optional[float] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "similarity": self.similarity, "cached_query": self.query,
                "created_at": self.created_at, "point_id": self.point_id}


def cache_point_id(analysis: QueryAnalysis) -> str:
    return str(uuid.uuid5(CACHE_NAMESPACE, f"{analysis.chip_key}::{analysis.cache_key}"))


class SemanticCache:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.s = settings or get_settings()
        self.l1: TTLCache[tuple[str, str], CachedAnswer] = TTLCache(
            maxsize=self.s.cache_l1_maxsize, ttl=self.s.cache_ttl_seconds)
        self._tasks: set[asyncio.Task] = set()
        self._pending_ids: set[str] = set()

    # ---------------- 读 ----------------
    async def l1_get(self, analysis: QueryAnalysis) -> Optional[CachedAnswer]:
        key = (analysis.cache_key, analysis.chip_key)
        hit = self.l1.get(key)
        if hit is None:
            return None
        if hit.point_id not in self._pending_ids and not await qd.cache_points_exist([hit.point_id]):
            self.l1.pop(key, None)  # 已被 GitOps 同步按芯片失效
            return None
        return hit

    async def l2_get(self, analysis: QueryAnalysis, vector: list[float]) -> Optional[CachedAnswer]:
        min_created = int(time.time()) - self.s.cache_ttl_seconds
        points = await qd.search_cache(vector, analysis.chips, min_created, self.s.cache_similarity_threshold)
        target = sorted(analysis.chips)
        for p in points:
            pl = p.payload or {}
            # 双重校验：相似度阈值 + 芯片集合完全一致
            if p.score > self.s.cache_similarity_threshold and sorted(pl.get("chip_model") or []) == target:
                hit = CachedAnswer(answer=pl["answer"], citations=pl.get("citations", []), chip_models=target,
                                   query=pl.get("query", ""), created_at=int(pl.get("created_at", 0)), level="l2",
                                   point_id=str(p.id), similarity=round(float(p.score), 6))
                self.l1[(analysis.cache_key, analysis.chip_key)] = hit  # 回填 L1
                return hit
        return None

    # ---------------- 写 ----------------
    def put_async(self, analysis: QueryAnalysis, vector: list[float], answer: str,
                  citations: list[dict[str, Any]], extra: Optional[dict[str, Any]] = None) -> None:
        now = int(time.time())
        pid = cache_point_id(analysis)
        self.l1[(analysis.cache_key, analysis.chip_key)] = CachedAnswer(
            answer=answer, citations=citations, chip_models=sorted(analysis.chips), query=analysis.question,
            created_at=now, level="l1", point_id=pid)
        payload = {
            "chip_model": sorted(analysis.chips), "chip_key": analysis.chip_key, "query": analysis.question,
            "cache_key": analysis.cache_key, "answer": answer, "citations": citations, "created_at": now,
            "chat_model": self.s.chat_model, **(extra or {}),
        }
        self._pending_ids.add(pid)

        async def _write() -> None:
            try:
                await qd.upsert_cache_point(pid, vector, payload)
            except Exception:  # noqa: BLE001 - 缓存写失败不影响主流程
                log.exception("语义缓存写入失败")
                self.l1.pop((analysis.cache_key, analysis.chip_key), None)
            finally:
                self._pending_ids.discard(pid)

        task = asyncio.create_task(_write())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """等待所有异步写入完成（服务关闭 / 测试时调用）。"""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # ---------------- 失效 ----------------
    def invalidate_l1(self, chips: Optional[Sequence[str]] = None) -> int:
        if not chips:
            n = len(self.l1)
            self.l1.clear()
            return n
        targets = set(chips)
        keys = [k for k, v in list(self.l1.items()) if targets & set(v.chip_models)]
        for k in keys:
            self.l1.pop(k, None)
        return len(keys)

    async def clear(self, chips: Optional[Sequence[str]] = None) -> int:
        await self.drain()
        n = self.invalidate_l1(chips)
        await qd.delete_cache(chips=chips)
        return n

    async def purge_expired(self) -> None:
        await qd.delete_cache(created_before=int(time.time()) - self.s.cache_ttl_seconds)

    async def count(self) -> int:
        return await qd.count_points(self.s.qdrant_cache_collection)
