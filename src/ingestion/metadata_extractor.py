"""级联元数据提取：芯片型号 (chip_model) / 外设模块 (module) / 勘误编号 (errata_id)。

数据来源与级联顺序
------------------
chip_model : PDF 文件名 (esp-chip-errata-zh_CN-master-esp32s3.pdf) → 文档标题正文；两者冲突直接报错。
errata_id  : 勘误条目标题中的官方勘误编号，如 ``3.8 [ADC-183] ...`` → ``ADC-183``。
             官方勘误表的“勘误编号”列使用的正是这一编码。它在文档改版、章节重排时保持不变，
             因此以它作为父块主键 (parent_id = {doc_id}#{errata_id})，
             避免章节号 (3.x) 整体后移时引发级联重算。
             两个特殊父块：summary_matrix（勘误汇总 / 版本矩阵）、chip_revision（芯片版本标识）。
module     : 勘误汇总表“类别”列 → 版本矩阵索引句中的“模块:”字段 → 勘误编号前缀 (ADC-183 → ADC)。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from src.config import ChipModel

SUMMARY_MATRIX_ID = "summary_matrix"
CHIP_REVISION_ID = "chip_revision"
SUMMARY_MODULE = "勘误汇总"
CHIP_REVISION_MODULE = "芯片版本标识"

# =============================================================================
# 文本规范化（修复 PDF 断行带来的伪空格 / 连字符）
# =============================================================================
_CJK = r"\u2e80-\u9fff\u3000-\u303f\uff00-\uffef"
_CJK_SPACE_RE = re.compile(rf"(?<=[{_CJK}])[ \t]+(?=[{_CJK}])")
_HYPHEN_WORD_RE = re.compile(r"(?<=[A-Za-z])-\s+(?=[a-z])")  # Down- load → Download
_HYPHEN_CODE_RE = re.compile(r"(?<=[A-Za-z0-9_.])-\s+(?=[A-Z0-9])")  # USBOTG- 4289 → USBOTG-4289
_INVISIBLE_RE = re.compile("[\u00ad\ufffe\u200b\u200c\u200d\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]{2,}")


def normalize_text(text: str) -> str:
    """规范化 Docling 抽取文本：去不可见字符、修复断词连字符、删除中文字符间的换行伪空格。"""
    if not text:
        return ""
    s = _INVISIBLE_RE.sub("", text).replace("\u00a0", " ")
    s = s.replace("\r", " ").replace("\n", " ")
    s = _HYPHEN_WORD_RE.sub("", s)
    s = _HYPHEN_CODE_RE.sub("-", s)
    s = _CJK_SPACE_RE.sub("", s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    return s.strip()


# =============================================================================
# chip_model
# =============================================================================
_FILENAME_CHIP_RE = re.compile(r"esp32(?:[-_]?(?P<suffix>[a-z]\d{1,2}))?(?![a-z0-9])", re.I)
_TEXT_CHIP_RE = re.compile(r"ESP32(?:-(?P<suffix>[A-Z]\d{1,2}))?(?![A-Za-z0-9])")
_CHIP_BY_VALUE = {m.value: m for m in ChipModel}


def _to_chip(suffix: Optional[str]) -> Optional[ChipModel]:
    value = "ESP32" if not suffix else f"ESP32-{suffix.upper()}"
    return _CHIP_BY_VALUE.get(value)


def chip_model_from_filename(path: str | Path) -> Optional[ChipModel]:
    """esp-chip-errata-zh_CN-master-esp32s31.pdf → ESP32-S31（取文件名中最后一个芯片标识）。"""
    matches = list(_FILENAME_CHIP_RE.finditer(Path(path).stem))
    return _to_chip(matches[-1].group("suffix")) if matches else None


def chip_model_from_text(text: str, head_chars: int = 3000) -> Optional[ChipModel]:
    """在文档开头（标题 / 首章）统计出现最多的芯片型号。"""
    counter = Counter(
        chip for m in _TEXT_CHIP_RE.finditer(text[:head_chars]) if (chip := _to_chip(m.group("suffix")))
    )
    return counter.most_common(1)[0][0] if counter else None


def resolve_chip_model(pdf_path: str | Path, text: str = "") -> ChipModel:
    """文件名为主、正文校验；冲突或均无法识别时抛出异常，杜绝跨芯片串台入库。"""
    by_name = chip_model_from_filename(pdf_path)
    by_text = chip_model_from_text(text) if text else None
    if by_name and by_text and by_name != by_text:
        raise ValueError(f"{Path(pdf_path).name}: 文件名芯片型号 {by_name.value} 与正文 {by_text.value} 不一致")
    chip = by_name or by_text
    if chip is None:
        raise ValueError(f"{Path(pdf_path).name}: 无法识别芯片型号")
    return chip


def doc_id_for(chip: ChipModel) -> str:
    """ESP32-S3 → esp32-s3_errata（同时作为 Markdown 文件名主干）。"""
    return f"{chip.value.lower()}_errata"


# =============================================================================
# 章节 / 勘误条目
# =============================================================================
class ChapterKind(str, Enum):
    CHIP_REVISION = "chip_revision"
    SUMMARY = "summary"
    ERRATA = "errata"
    OTHER = "other"


def classify_chapter(title: str) -> ChapterKind:
    t = re.sub(r"^\s*\d+\s*", "", title)
    if "版本标识" in t or "版本识别" in t:
        return ChapterKind.CHIP_REVISION
    if "错误描述" in t or "勘误描述" in t:
        return ChapterKind.ERRATA
    if t.strip() in {"勘误表", "勘误汇总", "勘误汇总表"}:
        return ChapterKind.SUMMARY
    return ChapterKind.OTHER


CHAPTER_HEADING_RE = re.compile(r"^(?P<num>\d{1,2})\s+(?P<title>\S.*)$")
SUBSECTION_HEADING_RE = re.compile(r"^(?P<num>\d{1,2}\.\d{1,3})\s+(?P<title>\S.*)$")
ERRATA_HEADING_RE = re.compile(
    r"^(?P<section>\d{1,2}(?:\.\d{1,3})+)\s*\[(?P<code>[^\[\]]+)\]\s*(?P<title>.*)$"
)
_CODE_IN_TEXT_RE = re.compile(r"^\s*\[(?P<code>[^\[\]]+)\]\s*(?P<rest>.*)$")


@dataclass(frozen=True)
class ErrataHeading:
    section: str  # 3.8（仅用于展示，可能随改版变化）
    errata_id: str  # ADC-183（稳定主键）
    title: str


def normalize_errata_code(code: str) -> str:
    return re.sub(r"\s+", "", normalize_text(code))


def parse_errata_heading(text: str) -> Optional[ErrataHeading]:
    m = ERRATA_HEADING_RE.match(normalize_text(text))
    if not m:
        return None
    return ErrataHeading(m["section"], normalize_errata_code(m["code"]), m["title"].strip())


def split_code_prefixed(text: str) -> tuple[Optional[str], str]:
    """'[ADC-183] SAR ADC2 ...' → ('ADC-183', 'SAR ADC2 ...')。"""
    m = _CODE_IN_TEXT_RE.match(text)
    if not m:
        return None, text.strip()
    return normalize_errata_code(m["code"]), m["rest"].strip()


def code_prefix(errata_id: str) -> Optional[str]:
    """ADC-183 → ADC；TWAI-3.13.1 → TWAI；802.15.4-9538 → 802.15.4。"""
    if "-" not in errata_id:
        return None
    prefix = errata_id.rsplit("-", 1)[0]
    if re.fullmatch(r"\d+(?:\.\d+)*", errata_id.rsplit("-", 1)[1]) is None:
        return None
    return prefix or None


# =============================================================================
# module
# =============================================================================
_FOOTNOTE_TAIL_RE = re.compile(r"^(?P<body>.*\S)\s+(?P<mark>\d)$")
_MODULE_IN_INDEX_RE = re.compile(r"模块:\s*(?P<module>[^|]+?)\s*\|")


def strip_footnote_mark(text: str, footnote_marks: frozenset[str] | set[str]) -> str:
    """去掉单元格末尾的脚注标号（如 '影响版本 1'），仅当该编号确实存在对应脚注时才剥离。"""
    m = _FOOTNOTE_TAIL_RE.match(text)
    return m["body"] if m and m["mark"] in footnote_marks else text


def clean_module(
    category: str,
    errata_id: Optional[str] = None,
    footnote_marks: frozenset[str] | set[str] = frozenset(),
) -> Optional[str]:
    """清洗勘误汇总表“类别”单元格：去脚注标号（ECDSA_DS 1 / ECDSA_DS1）、规范空白。"""
    text = strip_footnote_mark(normalize_text(category), footnote_marks)
    if not text:
        return None
    prefix = code_prefix(errata_id) if errata_id else None
    if prefix and footnote_marks and re.fullmatch(rf"{re.escape(prefix)}\d", text, re.I):
        text = text[:-1]  # 脚注标号与类别粘连：ECDSA_DS1 → ECDSA_DS
    return text or None


def extract_module(content: str, errata_id: Optional[str]) -> Optional[str]:
    """级联提取父块模块名：版本矩阵索引句 → 勘误编号前缀。"""
    m = _MODULE_IN_INDEX_RE.search(content)
    if m and m["module"].strip():
        return m["module"].strip()
    return code_prefix(errata_id) if errata_id else None


# =============================================================================
# 晶圆版本矩阵
# =============================================================================
VERSION_LABEL_RE = re.compile(r"(?:^|\s)(?P<ver>v\d+(?:\.\d+)+)$", re.I)  # "v0.0" 或单行表头 "影响版本 v0.0"
VERSION_IN_TEXT_RE = re.compile(r"v\d+(?:\.\d+)+", re.I)


def version_label(header_text: str) -> Optional[str]:
    m = VERSION_LABEL_RE.search(header_text or "")
    return m["ver"].lower() if m else None


def split_merged_category(category: str, codes: list[str]) -> Optional[dict[str, str]]:
    """纵向合并单元格被识别为一个类别（如 'ECC ECDSA_DS' 覆盖 ECC-11400 / ECDSA_DS-836）时，
    若这些勘误编号的前缀互不相同且均出现在类别文本中，则按前缀拆回各自模块。"""
    prefixes = {c: code_prefix(c) for c in codes}
    distinct = {p for p in prefixes.values() if p}
    tokens = {t.upper() for t in re.split(r"[\s/、，,]+", category) if t}
    if len(distinct) < 2 or not all(p.upper() in tokens for p in distinct):
        return None
    return {c: p for c, p in prefixes.items() if p}


def version_status(cell: str) -> str:
    """勘误汇总表版本列单元格 → 受影响状态描述。"""
    v = normalize_text(cell).upper().replace(" ", "")
    if v in {"Y", "YES", "是", "✓", "√"}:
        return "是"
    if v.startswith("Y") and "*" in v:
        return "是（部分批次）"
    if v in {"", "N", "NO", "-", "—", "否"}:
        return "否/已修复"
    return normalize_text(cell)
