"""黄金评测集：父块元数据解析 + 数据集结构 / 事实校验规则（构建与评测共用）。"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import select

from src.config import ChipModel
from src.db import postgres as pg
from src.ingestion.docling_parser import INDEX_TAG
from src.ingestion.metadata_extractor import CHIP_REVISION_ID, SUMMARY_MATRIX_ID
from src.retrieval.query_analyzer import QueryAnalyzer

CATEGORY_TARGETS: dict[str, int] = {
    "cross_chip_disambiguation": 35,
    "silicon_revision_matrix": 35,
    "hex_register_workaround": 30,
    "unanswerable_rejection": 20,
}
ID_PREFIX = {"cross_chip_disambiguation": "CC", "silicon_revision_matrix": "SR",
             "hex_register_workaround": "HR", "unanswerable_rejection": "UR"}
ANSWERABLE = tuple(c for c in CATEGORY_TARGETS if c != "unanswerable_rejection")
REQUIRED_FIELDS = ("id", "category", "question", "target_chips", "expected_parent_ids", "ground_truth")

# 勘误汇总表“类别”→ 外设族（用于判断“同名外设”跨芯片共有）
FAMILY_MAP = {
    "RISC-V CPU": "CPU", "CPU": "CPU", "SAR ADC": "ADC", "USB OTG": "USB", "USB-OTG": "USB",
    "RTC I2C": "I2C", "I2C": "I2C", "触摸传感器": "TOUCH", "时钟": "CLK", "复位": "RESET",
    "模拟电源": "ANALOG", "Analog": "ANALOG", "看门狗": "WDT", "晶振": "XTAL", "系统": "SYSTEM",
    "芯片启动": "BOOT", "cache": "CACHE", "AES/XTS-AES": "AES",
}
FAMILY_KEYWORDS = {
    "CPU": ("CPU",), "ADC": ("ADC",), "USB": ("USB",), "I2C": ("I2C", "IIC"), "TOUCH": ("触摸", "TOUCH"),
    "CLK": ("时钟", "CLK", "PLL", "RC_FAST"), "RESET": ("复位", "看门狗"), "ANALOG": ("模拟", "电源", "调压"),
    "RMT": ("RMT",), "SPI": ("SPI", "flash"), "ECDSA_DS": ("ECDSA",), "RTC": ("RTC",), "LEDC": ("LEDC", "PWM"),
}

_IDX_RE = re.compile(
    r"\[版本矩阵索引\] 芯片型号: (?P<chip>[^|]+?) \| 模块: (?P<module>[^|]+?) \| 勘误编号: (?P<code>[^|]+?) "
    r"\| 故障简述: (?P<summary>.+?) \| 晶圆版本状态: (?P<status>.+)$", re.M)
_STATUS_RE = re.compile(r"(v\d+\.\d+)\(受影响: ([^)]+)\)")
HEX_RE = re.compile(r"0x[0-9A-Fa-f][0-9A-Fa-f_]{2,}")
REG_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+[a-z]?(?![A-Za-z0-9_])")
CODE_RE = re.compile(r"\[(?P<code>[^\[\]]+)\]")
VERSION_RE = re.compile(r"v\d+\.\d+", re.I)


@dataclass
class ParentInfo:
    parent_id: str
    doc_id: str
    chip_model: str
    module: Optional[str]
    errata_id: str
    page_num: Optional[int]
    content: str
    title: str = ""
    summary: str = ""
    statuses: list[tuple[str, str]] = field(default_factory=list)
    workaround: str = ""
    solution: str = ""
    registers: list[str] = field(default_factory=list)
    hexes: list[str] = field(default_factory=list)

    @property
    def is_errata(self) -> bool:
        return self.errata_id not in (SUMMARY_MATRIX_ID, CHIP_REVISION_ID)

    @property
    def family(self) -> str:
        return peripheral_family(self.module or "")

    @property
    def affected_versions(self) -> list[str]:
        return [v for v, s in self.statuses if s.startswith("是")]


def peripheral_family(module: str) -> str:
    return FAMILY_MAP.get(module, module.upper())


def family_keywords(family: str, module: Optional[str]) -> tuple[str, ...]:
    return FAMILY_KEYWORDS.get(family, ()) + ((module,) if module else ())


def section_text(content: str, heading: str) -> str:
    """提取 `### {heading}` 小节正文（到下一个标题为止）。"""
    m = re.search(rf"^###\s+{re.escape(heading)}\s*$(?P<body>.*?)(?=^#{{1,4}}\s|\Z)", content, re.M | re.S)
    if not m:
        return ""
    lines = [ln for ln in m["body"].strip().split("\n") if ln.strip() and INDEX_TAG not in ln]
    return "\n".join(lines).strip()


def enrich(p: ParentInfo) -> ParentInfo:
    first = p.content.split("\n", 1)[0]
    p.title = re.sub(r"^#+\s*(\d+(?:\.\d+)*)?\s*(\[[^\]]+\])?\s*", "", first).strip()
    if (m := _IDX_RE.search(p.content)) and p.is_errata:
        p.summary = m["summary"].strip()
        p.statuses = _STATUS_RE.findall(m["status"])
    p.workaround = section_text(p.content, "变通方法")
    p.solution = section_text(p.content, "解决方案")
    body = "\n".join(ln for ln in p.content.split("\n") if INDEX_TAG not in ln)
    p.registers = sorted(set(REG_RE.findall(body)) - {p.errata_id})
    p.hexes = sorted(set(HEX_RE.findall(body)))
    return p


async def load_parents() -> list[ParentInfo]:
    async with pg.get_sessionmaker()() as session:
        rows = (await session.execute(select(pg.ParentChunk).order_by(pg.ParentChunk.parent_id))).scalars().all()
    return [enrich(ParentInfo(parent_id=r.parent_id, doc_id=r.doc_id, chip_model=r.chip_model, module=r.module,
                              errata_id=r.errata_id, page_num=r.page_num, content=r.content)) for r in rows]


# =============================================================================
# 数据集读写与校验
# =============================================================================
def load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "items" not in data:
        raise ValueError("golden_qa.json 缺少 items 字段")
    return data


def validate_dataset(items: list[dict[str, Any]], parents: list[ParentInfo]) -> list[str]:
    """结构 + 事实校验；返回错误列表（空列表表示 100% 通过）。"""
    errors: list[str] = []
    by_id = {p.parent_id: p for p in parents}
    valid_chips = {c.value for c in ChipModel}
    analyzer = QueryAnalyzer()

    counts = Counter(it.get("category") for it in items)
    for cat, n in CATEGORY_TARGETS.items():
        if counts.get(cat, 0) != n:
            errors.append(f"类别 {cat} 数量 {counts.get(cat, 0)} != {n}")
    if len(items) != sum(CATEGORY_TARGETS.values()):
        errors.append(f"总数 {len(items)} != {sum(CATEGORY_TARGETS.values())}")
    for k, v in Counter(it.get("id") for it in items).items():
        if v > 1:
            errors.append(f"id 重复: {k}")
    for k, v in Counter(it.get("question") for it in items).items():
        if v > 1:
            errors.append(f"问题重复: {k}")

    for it in items:
        iid = it.get("id", "?")
        missing = [f for f in REQUIRED_FIELDS if f not in it]
        if missing:
            errors.append(f"{iid}: 缺少字段 {missing}")
            continue
        cat, chips, expected = it["category"], it["target_chips"], it["expected_parent_ids"]
        if not str(iid).startswith(ID_PREFIX.get(cat, "??")):
            errors.append(f"{iid}: id 前缀与类别 {cat} 不符")
        if not chips or any(c not in valid_chips for c in chips):
            errors.append(f"{iid}: target_chips 非法 {chips}")
        if not str(it["ground_truth"]).strip():
            errors.append(f"{iid}: ground_truth 为空")
        detected = analyzer.analyze(it["question"])
        if detected.chip_source != "detected" or sorted(detected.chips) != sorted(chips):
            errors.append(f"{iid}: 问题中识别的芯片 {detected.chips} 与 target_chips {chips} 不一致")
        if cat == "unanswerable_rejection":
            if expected != []:
                errors.append(f"{iid}: 拒答题 expected_parent_ids 必须为空列表")
            meta = it.get("meta", {})
            chip_parents = [p for p in parents if p.chip_model in chips]
            if (code := meta.get("source_errata_id")) and any(p.errata_id == code for p in chip_parents):
                errors.append(f"{iid}: 目标芯片实际存在勘误 {code}")
            if (fam := meta.get("source_family")) and any(p.family == fam for p in chip_parents if p.is_errata):
                errors.append(f"{iid}: 目标芯片实际存在外设族 {fam} 的勘误")
            if (kw := meta.get("keyword")) and any(kw.lower() in p.content.lower() for p in chip_parents):
                errors.append(f"{iid}: 目标芯片勘误内容中出现关键词 {kw}")
        else:
            if not expected:
                errors.append(f"{iid}: 有解题 expected_parent_ids 不能为空")
            for pid in expected:
                if pid not in by_id:
                    errors.append(f"{iid}: expected_parent_id 不存在于数据库: {pid}")
                elif by_id[pid].chip_model not in chips:
                    errors.append(f"{iid}: {pid} 的芯片不在 target_chips 中")
    return errors
