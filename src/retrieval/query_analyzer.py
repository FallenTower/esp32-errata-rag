"""查询分析：芯片型号实体抽取（检索硬隔离路由）+ 硬件标准术语扩展（SPEC §4.1）。

- 芯片路由优先级：请求显式指定 chip_models > 问题中识别出的型号 > “全系列”意图 / 未识别 → 全部 9 款。
  识别支持 ESP32-S3 / esp32s3 / ESP32 S3 / 独立简写 “S3”，以及同一问题中的多个型号。
- 术语扩展：把口语化 / 别称映射到勘误表中的官方术语（如 CAN → TWAI、看门狗 → WDT），
  扩展词只追加到 BM25 稀疏查询；稠密向量与 Cross-Encoder 精排使用规范化后的原问题，避免语义漂移。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from src.config import ChipModel

# 内置基线型号：仅在未从 documents 表加载登记表时使用（如离线脚本直接调用）。
ALL_CHIPS: tuple[str, ...] = tuple(m.value for m in ChipModel)
# 完整型号：后缀不再写死，ESP32-C5 等新型号也能整体匹配；是否已登记由登记表核对。
# （旧实现把后缀写死为 S31|S2|...，未登记型号会被截断成 ESP32 而悄悄转到经典款勘误表）
_FULL_CHIP_RE = re.compile(
    rf"(?<![A-Za-z0-9])ESP[-_ ]?32(?:[-_ ]?(?P<suffix>[A-Z]\d{{1,2}}))?(?![A-Za-z0-9])", re.I
)
# 简写（“C3 的 ADC 问题”）只认已登记型号的后缀，避免把 v0、D0 等普通编号误当成芯片
_SHORT_TEMPLATE = r"(?<![A-Za-z0-9_\-.])(?P<suffix>{suffixes})(?![A-Za-z0-9_])"
_NO_CHIP_RE = re.compile(r"(?!)")
_ALL_CHIP_INTENT_RE = re.compile(r"所有芯片|全部芯片|全系列|各系列|各芯片|哪些芯片|哪款芯片|所有型号|哪些型号")
_ERRATA_CODE_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)+)-\d+(?:\.\d+)*(?![A-Za-z0-9])")
_VERSION_RE = re.compile(r"(?<![A-Za-z0-9])v\d+\.\d+(?![\d.])", re.I)
_PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]<>《》]+")

# (触发模式, 扩展的官方术语)
_TERM_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"看门狗|watchdog", ("WDT", "看门狗")),
    (r"(?<![A-Za-z])CAN(?![A-Za-z])|CAN\s*总线", ("TWAI",)),
    (r"串口", ("UART",)),
    (r"PWM|呼吸灯", ("LEDC",)),
    (r"红外|遥控", ("RMT",)),
    (r"模数转换|ADC|采样", ("SAR ADC",)),
    (r"深度睡眠|深睡", ("Deep-sleep",)),
    (r"浅睡眠|轻度睡眠|浅睡", ("Light-sleep",)),
    (r"低功耗|休眠|睡眠", ("Light-sleep", "Deep-sleep")),
    (r"触摸", ("触摸传感器", "TOUCH")),
    (r"晶振|时钟源", ("XTAL", "时钟")),
    (r"重启|复位", ("复位", "RES")),
    (r"烧录|下载固件|下载模式|下载功能", ("Download", "flash")),
    (r"缓存", ("cache",)),
    (r"外部内存|外部\s*RAM|外扩内存|PSRAM", ("PSRAM", "外部 SRAM")),
    (r"闪存", ("flash", "MSPI")),
    (r"以太网", ("EMAC", "PHY")),
    (r"IIC|I²C", ("I2C",)),
    (r"脉冲计数", ("PCNT",)),
    (r"Zigbee|Thread", ("802.15.4",)),
    (r"数字签名", ("ECDSA_DS",)),
    (r"加密", ("AES", "XTS-AES")),
    (r"芯片版本|晶圆版本|硅片版本|ECO|revision", ("芯片版本", "eFuse")),
    (r"修复|受影响|影响版本|哪些版本", ("影响版本", "解决方案")),
    (r"规避|绕过|workaround|解决办法|怎么办|如何避免", ("变通方法",)),
    (r"协处理器", ("ULP",)),
    (r"USB", ("USB-OTG", "USB Serial/JTAG")),
)
_TERM_RULES_COMPILED = tuple((re.compile(p, re.I), terms) for p, terms in _TERM_RULES)


@dataclass
class QueryAnalysis:
    question: str  # 原始问题
    normalized: str  # 芯片型号规范化后的问题（稠密向量 / 精排使用）
    chips: list[str]  # 检索硬隔离目标芯片
    chip_source: str  # explicit | detected | all_intent | default_all
    expansions: list[str] = field(default_factory=list)
    errata_codes: list[str] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)

    @property
    def chip_key(self) -> str:
        return ",".join(sorted(self.chips))

    @property
    def cache_key(self) -> str:
        """L1 精确缓存键：去空白 / 标点、统一小写。"""
        return _PUNCT_RE.sub("", self.normalized).lower()

    @property
    def dense_text(self) -> str:
        return self.normalized

    @property
    def sparse_text(self) -> str:
        return " ".join([self.normalized, *self.expansions])

    def to_dict(self) -> dict:
        return {
            "normalized": self.normalized, "chips": self.chips, "chip_source": self.chip_source,
            "expansions": self.expansions, "errata_codes": self.errata_codes, "versions": self.versions,
        }


def _canonical(suffix: Optional[str]) -> str:
    return "ESP32" if not suffix else f"ESP32-{suffix.upper()}"


def detect_chips(text: str, short_re: "re.Pattern[str]" = _NO_CHIP_RE) -> tuple[list[str], str]:
    """返回 (按出现顺序去重的芯片列表, 规范化文本)。short_re 为已登记型号后缀的简写正则。"""
    found: list[str] = []
    spans: list[tuple[int, int]] = []

    def _full(m: re.Match) -> str:
        chip = _canonical(m.group("suffix"))
        if chip not in found:
            found.append(chip)
        return chip

    normalized = _FULL_CHIP_RE.sub(_full, text)
    spans = [m.span() for m in _FULL_CHIP_RE.finditer(normalized)]
    for m in short_re.finditer(normalized):
        if any(s <= m.start() < e for s, e in spans):
            continue  # 已属于完整型号的一部分
        chip = _canonical(m.group("suffix"))
        if chip not in found:
            found.append(chip)
    return found, normalized


def expand_terms(text: str) -> list[str]:
    lowered = text.lower()
    out: list[str] = []
    for pattern, terms in _TERM_RULES_COMPILED:
        if pattern.search(text):
            out.extend(t for t in terms if t.lower() not in lowered and t not in out)
    return out


class QueryAnalyzer:
    def __init__(self, chips: Optional[Sequence[str]] = None) -> None:
        # 默认为内置基线；服务每次请求前会用 documents 表的登记表刷新（见 refresh）
        self.chips: tuple[str, ...] = tuple(chips) if chips else ALL_CHIPS
        self._short_re = self._build_short_re(self.chips)

    @staticmethod
    def _build_short_re(chips: Sequence[str]) -> "re.Pattern[str]":
        # 长后缀优先（S31 先于 S3），否则 “S31” 会被 “S3” 抢先匹配
        suffixes = sorted({c.split("-", 1)[1] for c in chips if "-" in c}, key=len, reverse=True)
        return re.compile(_SHORT_TEMPLATE.format(suffixes="|".join(map(re.escape, suffixes))), re.I) if suffixes \
            else _NO_CHIP_RE

    def set_chips(self, chips: Sequence[str]) -> None:
        """更新登记表；型号集合未变化时不重新编译正则。"""
        new = tuple(sorted(set(chips)))
        if new != tuple(sorted(self.chips)):
            self.chips = new
            self._short_re = self._build_short_re(new)

    async def refresh(self) -> tuple[str, ...]:
        """从 documents 表加载已登记型号（跨进程一致：页面增删文档后立即生效，无需重启）。"""
        from src.db import postgres as pg  # 延迟导入，避免检索模块与存储模块循环依赖

        self.set_chips(await pg.registered_chip_models())
        return self.chips

    def check_known(self, chips: Optional[Sequence[str]]) -> None:
        if chips and (unknown := [c for c in chips if c not in self.chips]):
            raise ValueError(f"未知芯片型号 {unknown}：库中尚未登记该型号")

    def analyze(self, question: str, chip_models: Optional[Sequence[str]] = None) -> QueryAnalysis:
        q = re.sub(r"\s+", " ", question).strip()
        detected, normalized = detect_chips(q, self._short_re)
        if chip_models:
            chips, source = list(dict.fromkeys(str(getattr(c, "value", c)).strip().upper() for c in chip_models)), "explicit"
        elif detected:
            chips, source = detected, "detected"
        elif _ALL_CHIP_INTENT_RE.search(q):
            chips, source = list(self.chips), "all_intent"
        else:
            chips, source = list(self.chips), "default_all"
        unknown = [c for c in chips if c not in self.chips]
        if unknown:
            raise ValueError(f"未知芯片型号 {unknown}：库中尚未登记该型号，请先在文档管理中上传对应的勘误表 PDF")
        if not chips:
            raise ValueError("尚未入库任何芯片文档，请先在文档管理中上传勘误表 PDF")
        return QueryAnalysis(
            question=q,
            normalized=normalized,
            chips=chips,
            chip_source=source,
            expansions=expand_terms(normalized),
            errata_codes=list(dict.fromkeys(m.group(0) for m in _ERRATA_CODE_RE.finditer(normalized)
                                            if not m.group(0).upper().startswith("ESP32"))),
            versions=list(dict.fromkeys(v.lower() for v in _VERSION_RE.findall(normalized))),
        )
