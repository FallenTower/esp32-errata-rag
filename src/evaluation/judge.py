"""LLM-as-a-Judge（遵循 Ragas 评估准则，结构化 JSON 裁判，分数由代码计算）。

Faithfulness   ：裁判把回答拆为原子事实陈述，逐条判断能否由检索上下文直接推出；
                 faithfulness = supported / total（无实质陈述时为 1.0；闭卷无上下文时记为 N/A）。
Answer Accuracy：对数据集中固定的标准答案要点逐条判定 correct / partial / wrong / missing；
                 accuracy = (correct + 0.5 × partial) / 要点数；有解题被拒答记 0。
                 拒答题：正确拒答记 1，否则记 0。
is_refusal     ：回答是否明确表示无法回答 / 勘误表无此问题（而非给出实质性缺陷结论）。
裁判只做逐项判定，不直接给总分，降低打分漂移；temperature=0。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

from src.evaluation.llm import LLMClient

JUDGE_SYSTEM = """你是严格、客观的 RAG 系统评测裁判，遵循 Ragas 评估准则，只输出 JSON 对象。

任务 A｜忠实度：把【待评回答】拆解为原子事实陈述，只拆与芯片缺陷现象、受影响版本、故障机理、寄存器/地址、规避措施相关的实质性陈述；
“资料未提供”“无法回答”等元陈述、溯源锚点、礼貌用语不计入。逐条判断该陈述能否由【检索上下文】直接推出（supported）。
若【检索上下文】为“无”，仍需拆解 claims，但 supported 一律为 false。

任务 B｜答案准确性：对照【标准答案要点】逐条判定待评回答：
- correct：准确覆盖该要点（版本号、寄存器名、结论一致）
- partial：部分正确或过于笼统
- wrong：与要点矛盾（如受影响版本说反、把其他芯片的问题当作目标芯片的问题、规避方案错误）
- missing：未提及

任务 C｜拒答识别：待评回答若明确表示无法回答、资料/勘误表中不存在或未收录该问题、该芯片无此勘误，且没有给出实质性缺陷结论，则 is_refusal=true。

输出格式：
{"claims": [{"text": "...", "supported": true}], "key_points": [{"index": 1, "verdict": "correct"}], "is_refusal": false, "comment": "一句话评语"}"""

VERDICT_SCORE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "missing": 0.0}
MAX_CONTEXT_CHARS = 2400
MAX_TOTAL_CONTEXT_CHARS = 10000


@dataclass
class JudgeResult:
    faithfulness: Optional[float]
    accuracy: float
    is_refusal: bool
    n_claims: int = 0
    n_supported: int = 0
    verdicts: list[str] = field(default_factory=list)
    comment: str = ""
    skipped: bool = False  # 门控拒答等无需调用裁判的情形

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_contexts(contexts: Sequence[str]) -> str:
    if not contexts:
        return "无（闭卷作答，未提供任何检索上下文）"
    out, total = [], 0
    for i, c in enumerate(contexts, start=1):
        c = c[:MAX_CONTEXT_CHARS]
        if total + len(c) > MAX_TOTAL_CONTEXT_CHARS:
            break
        out.append(f"[{i}] {c}")
        total += len(c)
    return "\n\n".join(out)


def build_judge_messages(item: dict[str, Any], answer: str, contexts: Sequence[str]) -> list[dict[str, str]]:
    points = item.get("key_points") or [item["ground_truth"]]
    user = (
        f"【题型】{item['category']}\n【目标芯片】{', '.join(item['target_chips'])}\n【问题】{item['question']}\n\n"
        "【标准答案要点】\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(points, start=1))
        + f"\n\n【检索上下文】\n{_format_contexts(contexts)}\n\n【待评回答】\n{answer or '（空回答）'}"
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def score(item: dict[str, Any], raw: dict[str, Any], has_context: bool) -> JudgeResult:
    n_points = len(item.get("key_points") or [item["ground_truth"]])
    claims = [c for c in raw.get("claims") or [] if isinstance(c, dict)]
    n_supported = sum(1 for c in claims if c.get("supported") is True)
    is_refusal = bool(raw.get("is_refusal"))
    verdict_by_idx = {}
    for kp in raw.get("key_points") or []:
        try:
            verdict_by_idx[int(kp.get("index"))] = str(kp.get("verdict", "missing")).lower()
        except (TypeError, ValueError):
            continue
    verdicts = [verdict_by_idx.get(i, "missing") for i in range(1, n_points + 1)]

    if not has_context:
        faithfulness = None
    else:
        faithfulness = 1.0 if not claims else n_supported / len(claims)

    if item["category"] == "unanswerable_rejection":
        accuracy = 1.0 if is_refusal else 0.0
    elif is_refusal:
        accuracy = 0.0
    else:
        accuracy = sum(VERDICT_SCORE.get(v, 0.0) for v in verdicts) / n_points
    return JudgeResult(faithfulness, round(accuracy, 4), is_refusal, len(claims), n_supported, verdicts,
                       str(raw.get("comment", ""))[:200])


def gate_refusal_result(item: dict[str, Any]) -> JudgeResult:
    """Full System 门控拒答：未调用 LLM，无任何事实陈述。"""
    acc = 1.0 if item["category"] == "unanswerable_rejection" else 0.0
    return JudgeResult(faithfulness=1.0, accuracy=acc, is_refusal=True, comment="置信度门控拒答", skipped=True)


async def judge(llm: LLMClient, item: dict[str, Any], answer: str, contexts: Sequence[str]) -> JudgeResult:
    raw = await llm.json(build_judge_messages(item, answer, contexts), temperature=0.0, max_tokens=2000)
    return score(item, raw, has_context=bool(contexts))
