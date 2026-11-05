"""向量化：稠密向量 (DashScope EMBEDDING_MODEL) + BM25 稀疏向量（文档侧入库 / 查询侧检索共用同一分词器）。

稠密：OpenAI 兼容接口批量调用，按 EMBEDDING_BATCH_SIZE 分批、EMBEDDING_CONCURRENCY 并发，
      记录调用次数 / 文本数 / token 数，供增量同步统计“0 Embedding 调用”。
稀疏：文档侧 BM25 词频饱和权重
          w(t) = tf · (k1 + 1) / (tf + k1 · (1 - b + b · |d| / avgdl))
      IDF 由 Qdrant 集合的 Modifier.IDF 在服务端按全集合统计动态计算，
      因此新增 / 修改子块无需重算存量文档的稀疏向量；avgdl 取固定常数同理。
      分词：硬件技术实体（十六进制地址、寄存器名、勘误编号、版本号、芯片型号）整体保留并拆出子词，
      中文部分使用 jieba 搜索引擎模式。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

import jieba
from openai import AsyncOpenAI
from qdrant_client import models

from src.config import Settings, get_settings

log = logging.getLogger(__name__)
jieba.setLogLevel(logging.WARNING)


# =============================================================================
# 稠密向量
# =============================================================================
@dataclass
class EmbeddingStats:
    calls: int = 0
    texts: int = 0
    tokens: int = 0

    def reset(self) -> None:
        self.calls = self.texts = self.tokens = 0


class DenseEmbedder:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.s = settings or get_settings()
        self.client = AsyncOpenAI(
            api_key=self.s.dashscope_api_key.get_secret_value(),
            base_url=self.s.dashscope_base_url,
            timeout=60,
            max_retries=3,  # 429 / 5xx 指数退避重试
        )
        self.stats = EmbeddingStats()
        self._sem = asyncio.Semaphore(self.s.embedding_concurrency)

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        async with self._sem:
            resp = await self.client.embeddings.create(
                model=self.s.embedding_model,
                input=batch,
                dimensions=self.s.embedding_dim,
                encoding_format="float",
            )
        self.stats.calls += 1
        self.stats.texts += len(batch)
        self.stats.tokens += int(getattr(resp.usage, "total_tokens", 0) or 0)
        vectors = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        bad = [len(v) for v in vectors if len(v) != self.s.embedding_dim]
        if bad or len(vectors) != len(batch):
            raise RuntimeError(f"Embedding 返回异常: 期望 {len(batch)}×{self.s.embedding_dim}，实际维度 {bad[:3]}")
        return vectors

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        n = self.s.embedding_batch_size
        batches = [list(texts[i:i + n]) for i in range(0, len(texts), n)]
        results = await asyncio.gather(*(self._embed_batch(b) for b in batches))
        return [v for batch in results for v in batch]

    async def close(self) -> None:
        await self.client.close()


# =============================================================================
# BM25 稀疏向量
# =============================================================================
# 技术实体：十六进制地址 / 带分隔符的标识符（寄存器、勘误编号、芯片型号、版本号）/ 普通英文数字词
_TECH_TOKEN_RE = re.compile(
    r"0x[0-9A-Fa-f][0-9A-Fa-f_]*"
    r"|[A-Za-z0-9]+(?:[_\-.][A-Za-z0-9]+)+"
    r"|[A-Za-z]+[0-9]*[A-Za-z0-9]*"
    r"|[0-9]+"
)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_STOPWORDS = frozenset(
    "的 了 和 与 及 或 在 是 为 对 将 被 由 从 等 中 时 后 前 上 下 可 会 能 该 此 其 并 且 若 如果 "
    "则 也 都 而 以 于 之 用 即 这 那 个 一个 进行 使用 可能 需要 导致 如下 以下 the a an of to and "
    "or in on for is are be by with".split()
)
_DOMAIN_WORDS = (
    "看门狗", "晶振", "欠压复位", "协处理器", "触摸传感器", "数字签名", "调压器", "占空比", "分频器",
    "下降沿", "上升沿", "死锁", "唤醒", "睡眠模式", "寄存器", "中断", "晶圆", "外设", "总线", "仲裁",
    "填充错误", "帧间间隔", "非对齐", "读写错误", "电源域", "丝印", "变通方法", "解决方案",
)
for _w in _DOMAIN_WORDS:
    jieba.add_word(_w, freq=20000)


def tokenize(text: str) -> list[str]:
    """混合分词：技术实体整体 + 子词，中文 jieba 搜索模式，ASCII 统一小写。"""
    tokens: list[str] = []
    for m in _TECH_TOKEN_RE.finditer(text):
        tok = m.group(0).lower()
        if tok.startswith("0x"):
            tokens.append(tok)
            compact = tok.replace("_", "")
            if compact != tok:
                tokens.append(compact)  # 0x3ff4_0000 与 0x3ff40000 均可命中
            continue
        tokens.append(tok)
        parts = re.split(r"[_\-.]", tok)
        if len(parts) > 1:
            tokens.extend(p for p in parts if len(p) >= 2 and not p.isdigit())
    for m in _CJK_RUN_RE.finditer(text):
        for w in jieba.cut_for_search(m.group(0)):
            if len(w) >= 2 and w not in _STOPWORDS:
                tokens.append(w)
    return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]


def token_index(token: str) -> int:
    """稳定 32 位哈希（Qdrant 稀疏向量下标为 uint32），跨进程 / 跨版本一致。"""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "little")


class BM25SparseEncoder:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        s = settings or get_settings()
        self.k1, self.b, self.avgdl = s.bm25_k1, s.bm25_b, s.bm25_avg_doc_len

    def encode_document(self, text: str) -> models.SparseVector:
        tokens = tokenize(text)
        dl = max(len(tokens), 1)
        tf: Counter[int] = Counter(token_index(t) for t in tokens)
        norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        items = sorted((idx, cnt * (self.k1 + 1) / (cnt + norm)) for idx, cnt in tf.items())
        return models.SparseVector(indices=[i for i, _ in items], values=[round(v, 6) for _, v in items])

    def encode_documents(self, texts: Sequence[str]) -> list[models.SparseVector]:
        return [self.encode_document(t) for t in texts]

    @staticmethod
    def encode_query(text: str) -> models.SparseVector:
        """查询侧：每个去重词项权重 1.0，与文档侧 TF 饱和权重点积后再乘服务端 IDF，即 BM25 得分。"""
        indices = sorted({token_index(t) for t in tokenize(text)})
        return models.SparseVector(indices=indices, values=[1.0] * len(indices))
