"""置信度门控 + 强溯源锚点流式生成（SPEC §4.4 / §4.5）。

- 门控：精排 Top-1 分数 < CONFIDENCE_THRESHOLD (0.40) → 返回标准拒答，完全不调用 LLM。
- 生成：CHAT_MODEL 流式输出，结构固定为
      【结论与受影响版本】 → 【故障触发机理】 → 【官方规避措施 (Workaround)】
  每条核心结论句末附锚点 [来源: {chip_model} 勘误表 | 编号: {errata_id} | 页码: P{page_num}]。
  参考资料中直接给出每个父块的标准锚点字符串，要求模型原样复制，降低格式漂移与编造风险。
- 后校验：抽取答案中全部锚点，逐一核对 (芯片, 编号, 页码) 是否属于本次提供的父块且芯片在目标范围内；
  若模型未输出任何有效锚点，追加“参考来源”脚注兜底，保证每个答案都可溯源。
"""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from openai import AsyncOpenAI

from src.config import Settings, get_settings
from src.retrieval.query_analyzer import QueryAnalysis

SECTION_TITLES: tuple[str, ...] = ("【结论与受影响版本】", "【故障触发机理】", "【官方规避措施 (Workaround)】")
ANCHOR_RE = re.compile(
    r"\[来源:\s*(?P<chip>ESP32(?:-[A-Z]\d{1,2})?)\s*勘误表\s*\|\s*编号:\s*(?P<errata>[^|\]]+?)\s*"
    r"\|\s*页码:\s*P(?P<page>\d+|\?)\s*\]"
)


@dataclass
class ContextParent:
    parent_id: str
    chip_model: str
    errata_id: str
    module: Optional[str]
    page_num: Optional[int]
    content: str
    score: float

    @property
    def anchor(self) -> str:
        page = self.page_num if self.page_num is not None else "?"
        return f"[来源: {self.chip_model} 勘误表 | 编号: {self.errata_id} | 页码: P{page}]"

    @property
    def anchor_key(self) -> tuple[str, str, str]:
        return self.chip_model, self.errata_id, str(self.page_num if self.page_num is not None else "?")

    def citation(self) -> dict[str, Any]:
        return {"chip_model": self.chip_model, "errata_id": self.errata_id, "page_num": self.page_num,
                "module": self.module, "parent_id": self.parent_id, "score": round(self.score, 4),
                "anchor": self.anchor}


@dataclass
class CitationReport:
    anchors: list[dict[str, str]] = field(default_factory=list)
    invalid: list[dict[str, str]] = field(default_factory=list)  # 不属于本次资料的锚点（疑似编造）
    cross_chip: list[dict[str, str]] = field(default_factory=list)  # 芯片不在目标范围（串台）
    sections_present: list[str] = field(default_factory=list)
    sections_in_order: bool = False
    footer_appended: bool = False

    @property
    def valid_count(self) -> int:
        return len(self.anchors) - len(self.invalid)

    @property
    def ok(self) -> bool:
        return self.valid_count > 0 and not self.invalid and not self.cross_chip

    def to_dict(self) -> dict[str, Any]:
        return {"anchors": len(self.anchors), "valid": self.valid_count, "invalid": self.invalid,
                "cross_chip": self.cross_chip, "sections_present": self.sections_present,
                "sections_in_order": self.sections_in_order, "footer_appended": self.footer_appended,
                "ok": self.ok}


# =============================================================================
# 门控
# =============================================================================
def passes_gate(top_score: Optional[float], threshold: float) -> bool:
    return top_score is not None and top_score >= threshold


def refusal_message(analysis: QueryAnalysis, top_score: Optional[float], threshold: float) -> str:
    chips = "、".join(analysis.chips) if len(analysis.chips) <= 3 else f"{len(analysis.chips)} 款芯片"
    score = f"{top_score:.2f}" if top_score is not None else "无候选"
    return (
        f"抱歉，在已收录的 {chips} 勘误表中未检索到与该问题足够相关的勘误条目"
        f"（精排最高置信度 {score} < 阈值 {threshold:.2f}）。为避免给出误导性的排障结论，本系统不作推测性回答。\n"
        "建议：① 确认芯片型号是否正确；② 使用外设名称（如 SAR ADC、TWAI、RTC）或勘误编号（如 ADC-183）重新提问；"
        "③ 若问题不属于芯片勘误范畴，请查阅对应芯片的技术参考手册。"
    )


# =============================================================================
# Prompt
# =============================================================================
SYSTEM_PROMPT = """你是乐鑫 ESP32 全系列芯片勘误表（Errata）技术支持专家，只能依据用户提供的【参考资料】回答。

强制规则：
1. 严格按以下三段结构输出，三个标题原样保留、顺序不可调整：
【结论与受影响版本】
【故障触发机理】
【官方规避措施 (Workaround)】
2. 每条核心结论句的句末必须附带溯源锚点，锚点只能从参考资料给出的“锚点”字段原样复制，
   格式为 [来源: 芯片型号 勘误表 | 编号: 勘误编号 | 页码: P页码]，严禁编造或改写锚点。
3. 【结论与受影响版本】中必须逐一列出各晶圆版本（如 v0.0 / v0.1 / v0.2）的受影响状态，
   “部分批次受影响”“已修复”等表述必须与资料一致。
4. 只回答目标芯片型号的问题，严禁引用目标芯片以外型号的资料；涉及多个目标芯片时须分别说明。
5. 资料中寄存器名、十六进制地址、勘误编号、ESP-IDF 版本号须原样保留，不得改写。
6. 若参考资料不足以回答某一段，在该段写明“勘误表未提供相关信息”，不得使用资料以外的知识推测。
7. 使用简体中文，专业、简洁，不输出与问题无关的寒暄。"""


def build_messages(question: str, analysis: QueryAnalysis, parents: Sequence[ContextParent]) -> list[dict[str, str]]:
    blocks = []
    for i, p in enumerate(parents, start=1):
        blocks.append(
            f"【资料 {i}】芯片: {p.chip_model} | 模块: {p.module or '-'} | 勘误编号: {p.errata_id} | "
            f"页码: P{p.page_num if p.page_num is not None else '?'}\n锚点: {p.anchor}\n{p.content}"
        )
    user = (
        f"目标芯片: {', '.join(analysis.chips)}\n\n【参考资料】\n" + "\n\n---\n\n".join(blocks)
        + f"\n\n【用户问题】\n{question}\n\n请严格按规定的三段结构作答，每条核心结论句末附原样复制的锚点。"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# =============================================================================
# 后校验
# =============================================================================
def validate_citations(answer: str, parents: Sequence[ContextParent], target_chips: Sequence[str]) -> CitationReport:
    allowed = {p.anchor_key for p in parents}
    report = CitationReport()
    for m in ANCHOR_RE.finditer(answer):
        a = {"chip_model": m["chip"], "errata_id": m["errata"].strip(), "page": m["page"], "text": m.group(0)}
        report.anchors.append(a)
        if (a["chip_model"], a["errata_id"], a["page"]) not in allowed:
            report.invalid.append(a)
        if a["chip_model"] not in target_chips:
            report.cross_chip.append(a)
    positions = [answer.find(t) for t in SECTION_TITLES]
    report.sections_present = [t for t, pos in zip(SECTION_TITLES, positions) if pos >= 0]
    report.sections_in_order = all(p >= 0 for p in positions) and positions == sorted(positions)
    return report


def citation_footer(parents: Sequence[ContextParent]) -> str:
    return "\n\n参考来源：\n" + "\n".join(f"- {p.anchor}" for p in parents)


# =============================================================================
# 流式生成
# =============================================================================
@dataclass
class GenerationStats:
    first_token_ms: Optional[float] = None
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AnswerGenerator:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.s = settings or get_settings()
        self.client = AsyncOpenAI(api_key=self.s.dashscope_api_key.get_secret_value(),
                                  base_url=self.s.dashscope_base_url, timeout=self.s.chat_timeout, max_retries=2)

    async def stream(self, messages: list[dict[str, str]], stats: GenerationStats) -> AsyncIterator[str]:
        t0 = time.perf_counter()
        stream = await self.client.chat.completions.create(
            model=self.s.chat_model,
            messages=messages,
            stream=True,
            temperature=self.s.chat_temperature,
            max_tokens=self.s.chat_max_tokens,
            stream_options={"include_usage": True},
            extra_body={"enable_thinking": False},  # 关闭思考模式，降低首 token 时延
        )
        try:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    if stats.first_token_ms is None:
                        stats.first_token_ms = (time.perf_counter() - t0) * 1000
                    yield chunk.choices[0].delta.content
                if getattr(chunk, "usage", None):
                    stats.prompt_tokens = int(chunk.usage.prompt_tokens or 0)
                    stats.completion_tokens = int(chunk.usage.completion_tokens or 0)
        finally:  # 客户端断开时及时关闭上游连接，停止计费
            close = getattr(stream, "close", None)
            if close is not None:
                await close()
            stats.total_ms = (time.perf_counter() - t0) * 1000

    async def close(self) -> None:
        await self.client.close()
