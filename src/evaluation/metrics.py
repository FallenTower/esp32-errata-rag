"""评测指标：检索（Hit@5 / MRR@5 / 跨芯片污染率）、生成（忠实度 / 准确率 / Δ）、拒答 F1、延迟分位数。"""

from __future__ import annotations

import math
from statistics import mean
from typing import Any, Iterable, Optional, Sequence


def hit_and_rr(retrieved_parent_ids: Sequence[Optional[str]], expected: Iterable[str], k: int = 5) -> tuple[float, float]:
    """首个命中 expected 的排名 r → (1, 1/r)；Top-k 内未命中 → (0, 0)。"""
    exp = set(expected)
    for rank, pid in enumerate(retrieved_parent_ids[:k], start=1):
        if pid in exp:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def pollution_rate(retrieved_chips: Sequence[str], target_chips: Iterable[str], k: int = 5) -> Optional[float]:
    """Top-k 结果中非目标芯片文档块所占比例。"""
    top = list(retrieved_chips[:k])
    if not top:
        return None
    targets = set(target_chips)
    return sum(1 for c in top if c not in targets) / len(top)


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """线性插值分位数（与 numpy.percentile 默认一致）。"""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def safe_mean(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


def paired_bootstrap(diffs: Sequence[float], n_resamples: int = 10000, seed: int = 20261105,
                     alpha: float = 0.05) -> dict[str, Any]:
    """配对 bootstrap：对逐题差值 (A - B) 重采样，给出均值差的 (1-alpha) 百分位置信区间与胜/负/平题数。"""
    import random

    d = list(diffs)
    if not d:
        return {"mean": None, "lo": None, "hi": None, "wins": 0, "losses": 0, "ties": 0, "n": 0}
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return {"mean": sum(d) / n, "lo": boots[int(alpha / 2 * n_resamples)],
            "hi": boots[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))],
            "wins": sum(1 for x in d if x > 0), "losses": sum(1 for x in d if x < 0),
            "ties": sum(1 for x in d if x == 0), "n": n}


def cited_foreign_chips(answer: str, target_chips: Iterable[str]) -> list[str]:
    """回答层串台：锚点 [来源: 芯片 勘误表 | …] 中出现的非目标芯片（仅适用于本系统锚点格式的回答）。"""
    from src.retrieval.generator import ANCHOR_RE

    targets = set(target_chips)
    return sorted({m["chip"] for m in ANCHOR_RE.finditer(answer or "") if m["chip"] not in targets})


def rejection_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """以“拒答”为正类：TP=拒答题被拒答，FP=有解题被拒答，FN=拒答题被作答（胡编）。"""
    tp = sum(1 for r in rows if r["category"] == "unanswerable_rejection" and r["is_refusal"])
    fn = sum(1 for r in rows if r["category"] == "unanswerable_rejection" and not r["is_refusal"])
    fp = sum(1 for r in rows if r["category"] != "unanswerable_rejection" and r["is_refusal"])
    n_unans = tp + fn
    n_ans = sum(1 for r in rows if r["category"] != "unanswerable_rejection")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "rejection_accuracy": tp / n_unans if n_unans else None,
            "false_refusal_rate": fp / n_ans if n_ans else None}


def summarize_system(rows: Sequence[dict[str, Any]], has_retrieval: bool) -> dict[str, Any]:
    """单个实验组的汇总指标。rows 为逐题结果。"""
    answerable = [r for r in rows if r["category"] != "unanswerable_rejection"]
    out: dict[str, Any] = {
        "n": len(rows),
        "n_answerable": len(answerable),
        "errors": sum(1 for r in rows if r.get("error")),
        "faithfulness": safe_mean(r["faithfulness"] for r in answerable),
        "answer_accuracy": safe_mean(r["accuracy"] for r in answerable),
        "latency_p50_ms": percentile([r["latency_ms"] for r in rows], 50),
        "latency_p95_ms": percentile([r["latency_ms"] for r in rows], 95),
        **rejection_stats(rows),
    }
    if has_retrieval:
        out.update({
            "hit_rate_at_5": safe_mean(r["hit"] for r in answerable),
            "mrr_at_5": safe_mean(r["rr"] for r in answerable),
            "cross_chip_pollution": safe_mean(r["pollution"] for r in answerable),
            "retrieval_p50_ms": percentile([r["retrieval_ms"] for r in rows if r.get("retrieval_ms")], 50),
            "retrieval_p95_ms": percentile([r["retrieval_ms"] for r in rows if r.get("retrieval_ms")], 95),
        })
    by_cat: dict[str, dict[str, Optional[float]]] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {"n": len(sub), "accuracy": safe_mean(r["accuracy"] for r in sub)}
        if has_retrieval and cat != "unanswerable_rejection":
            by_cat[cat].update({"hit_rate_at_5": safe_mean(r["hit"] for r in sub),
                                "mrr_at_5": safe_mean(r["rr"] for r in sub),
                                "cross_chip_pollution": safe_mean(r["pollution"] for r in sub)})
    out["by_category"] = by_cat
    return out
