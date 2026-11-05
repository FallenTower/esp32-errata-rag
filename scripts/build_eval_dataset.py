"""构建 120 条黄金评测集 data/eval/golden_qa.json（逆向合成 + 规则校验）。

流程
----
1. 读取 PostgreSQL parent_chunks（114 个真实父块），解析版本矩阵、变通方法 / 解决方案、寄存器 / 十六进制地址。
2. 按 4 类做确定性分层抽样（seed=42），每类额外预留备选槽位：
   ① cross_chip_disambiguation 35：外设族在 ≥2 款芯片中均有勘误（CPU / ADC / RMT / SPI / RTC / I2C …），按外设族轮转抽样
   ② silicon_revision_matrix   35：芯片 + 晶圆版本 + 勘误，“受影响 / 未受影响或已修复”均衡；要点由版本矩阵规则生成
   ③ hex_register_workaround   30：按寄存器 / 十六进制地址密度排序抽样，问题必须原样包含技术实体
   ④ unanswerable_rejection    20：12 道“张冠李戴”（目标芯片无该外设族 / 勘误编号）+ 8 道“无中生有”（目标芯片勘误中从未出现的外设）
3. CHAT_MODEL 逆向合成问题（①③ 同时提炼标准答案要点），规则校验失败则带反馈重试，仍失败由备选槽位补位。
4. 全量校验：数量 / 结构 / 芯片路由一致性 / expected_parent_ids 100% 回表存在 / 拒答题目标芯片确无该勘误。

用法：
    python scripts/build_eval_dataset.py                  # 构建（复用 .cache/eval 下已通过校验的草稿）
    python scripts/build_eval_dataset.py --regenerate     # 忽略草稿缓存重新合成
    python scripts/build_eval_dataset.py --validate-only  # 仅校验现有 golden_qa.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.db import postgres as pg  # noqa: E402
from src.evaluation.dataset import (  # noqa: E402
    CATEGORY_TARGETS, HEX_RE, ID_PREFIX, REG_RE, VERSION_RE, ParentInfo, family_keywords, load_dataset,
    load_parents, validate_dataset,
)
from src.evaluation.llm import LLMClient  # noqa: E402
from src.ingestion.git_ops_pipeline import MarkdownGitRepo  # noqa: E402
from src.retrieval.query_analyzer import QueryAnalyzer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
for _n in ("httpx", "httpx2", "openai"):
    logging.getLogger(_n).setLevel(logging.WARNING)
log = logging.getLogger("build_eval")

OUT_PATH = ROOT / "data" / "eval" / "golden_qa.json"
DRAFT_PATH = ROOT / ".cache" / "eval" / "dataset_drafts.json"
SEED = 42
SPARE = {"cross_chip_disambiguation": 10, "silicon_revision_matrix": 10, "hex_register_workaround": 10,
         "unanswerable_rejection": 0}
N_MISMATCH, N_FABRICATED = 12, 8
MAX_ATTEMPTS = 3
SYNTH_SYSTEM = "你是乐鑫 ESP32 芯片勘误表评测数据集构建专家，严格依据给定原文构造测试题，只输出 JSON 对象。"
CODE_LIKE_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)+)-\d+(?:\.\d+)*(?![A-Za-z0-9])")

# “无中生有”：外设显示名 → 校验关键词（目标芯片的全部父块中都不得出现该关键词）
FAKE_PERIPHERALS = [
    ("I2S 音频接口", "I2S"), ("SDIO 从机接口", "SDIO"), ("MIPI-CSI 摄像头接口", "MIPI"), ("以太网 MAC", "以太网"),
    ("JPEG 编解码器", "JPEG"), ("温度传感器", "温度传感器"), ("DAC 数模转换器", "DAC"), ("SD/MMC 主机控制器", "SDMMC"),
    ("PARLIO 并行 IO", "PARLIO"), ("蓝牙 LE 控制器", "蓝牙"),
]


@dataclass
class Slot:
    key: str
    category: str
    target_chips: list[str]
    expected_parent_ids: list[str]
    parent: Optional[ParentInfo]
    meta: dict[str, Any] = field(default_factory=dict)
    rule_points: list[str] = field(default_factory=list)


# =============================================================================
# 抽样规划
# =============================================================================
def _round_robin(groups: list[list[Any]]) -> list[Any]:
    out, i = [], 0
    while any(groups):
        g = groups[i % len(groups)]
        if g:
            out.append(g.pop(0))
        i += 1
        if i > 10000:
            break
    return out


def plan_cross_chip(errata: list[ParentInfo], rng: random.Random, n: int) -> list[Slot]:
    fam_chips: dict[str, set[str]] = defaultdict(set)
    for p in errata:
        fam_chips[p.family].add(p.chip_model)
    shared = sorted((f for f, c in fam_chips.items() if len(c) >= 2), key=lambda f: (-len(fam_chips[f]), f))
    groups = []
    for fam in shared:
        by_chip = defaultdict(list)
        for p in sorted((p for p in errata if p.family == fam), key=lambda p: p.parent_id):
            by_chip[p.chip_model].append(p)
        chip_lists = [by_chip[c] for c in sorted(by_chip)]
        for lst in chip_lists:
            rng.shuffle(lst)
        groups.append(_round_robin(chip_lists))
    slots = []
    for p in _round_robin(groups)[:n]:
        others = sorted(fam_chips[p.family] - {p.chip_model})
        slots.append(Slot(f"CC::{p.parent_id}", "cross_chip_disambiguation", [p.chip_model], [p.parent_id], p,
                          {"source_parent_id": p.parent_id, "errata_id": p.errata_id, "family": p.family,
                           "module": p.module, "chips_sharing_family": others}))
    return slots


def _verdict(status: str) -> str:
    if status.startswith("是（部分"):
        return "受该勘误影响（仅部分批次）"
    if status.startswith("是"):
        return "受该勘误影响"
    return "不受该勘误影响（未受影响或已修复）"


def plan_revision(errata: list[ParentInfo], rng: random.Random, n: int) -> list[Slot]:
    neg, pos = defaultdict(list), defaultdict(list)
    for p in errata:
        if not p.statuses:
            continue
        negs = [v for v, s in p.statuses if not s.startswith("是")]
        poss = [v for v, s in p.statuses if s.startswith("是")]
        if negs:
            neg[p.chip_model].append((p, rng.choice(negs)))
        if poss:
            partial = [v for v, s in p.statuses if "部分" in s]
            pos[p.chip_model].append((p, partial[0] if partial else rng.choice(poss)))
    for d in (neg, pos):
        for lst in d.values():
            rng.shuffle(lst)
    neg_q = _round_robin([neg[c] for c in sorted(neg)])
    pos_q = _round_robin([pos[c] for c in sorted(pos)])
    slots, used = [], set()
    i = 0
    while len(slots) < n and (neg_q or pos_q):
        q = neg_q if (i % 2 == 0 and neg_q) or not pos_q else pos_q
        p, ver = q.pop(0)
        i += 1
        if p.parent_id in used:
            continue
        used.add(p.parent_id)
        status = dict(p.statuses)[ver]
        points = [f"{p.chip_model} {ver} 芯片{_verdict(status)}：{p.errata_id}（{p.summary}）",
                  f"该勘误受影响的晶圆版本为 {', '.join(p.affected_versions) or '无'}"]
        if p.solution:
            points.append(f"官方解决方案：{p.solution.split(chr(10))[0][:120]}")
        slots.append(Slot(f"SR::{p.parent_id}::{ver}", "silicon_revision_matrix", [p.chip_model],
                          [p.parent_id, f"{p.doc_id}#summary_matrix"], p,
                          {"source_parent_id": p.parent_id, "errata_id": p.errata_id, "version": ver,
                           "status": status, "include_code": len(slots) % 2 == 0}, points))
    return slots


def plan_hex(errata: list[ParentInfo], rng: random.Random, n: int, per_chip_cap: int = 7) -> list[Slot]:
    def score(p: ParentInfo) -> float:
        return 3 * len(p.hexes) + 2 * min(len(p.registers), 5) + (1 if p.workaround else 0) + rng.random() * 0.1

    ranked = sorted((p for p in errata if p.workaround and (p.registers or p.hexes)), key=score, reverse=True)
    ranked += sorted((p for p in errata if p.workaround and not (p.registers or p.hexes)), key=score, reverse=True)
    slots, per_chip = [], defaultdict(int)
    for p in ranked:
        if per_chip[p.chip_model] >= per_chip_cap:
            continue
        per_chip[p.chip_model] += 1
        tokens = p.hexes[:5] + p.registers[:8] + [p.errata_id]
        slots.append(Slot(f"HR::{p.parent_id}", "hex_register_workaround", [p.chip_model], [p.parent_id], p,
                          {"source_parent_id": p.parent_id, "errata_id": p.errata_id, "tokens": tokens}))
        if len(slots) >= n:
            break
    return slots


def plan_unanswerable(parents: list[ParentInfo], rng: random.Random) -> list[Slot]:
    errata = [p for p in parents if p.is_errata]
    chips = sorted({p.chip_model for p in parents})
    by_chip = {c: [p for p in parents if p.chip_model == c] for c in chips}
    fam_chips: dict[str, set[str]] = defaultdict(set)
    for p in errata:
        fam_chips[p.family].add(p.chip_model)

    def eligible(src: ParentInfo, chip: str) -> bool:
        cp = by_chip[chip]
        return (chip != src.chip_model and src.family not in {p.family for p in cp if p.is_errata}
                and not any(p.errata_id == src.errata_id or src.errata_id in p.content for p in cp))

    slots: list[Slot] = []
    sources = sorted(errata, key=lambda p: (len(fam_chips[p.family]), p.parent_id))  # 独有外设优先
    rng.shuffle(sources)
    sources.sort(key=lambda p: len(fam_chips[p.family]))
    used_fam, target_rr = set(), 0
    for src in sources:
        if len(slots) >= N_MISMATCH + 4:
            break
        if src.family in used_fam:
            continue
        cands = [c for c in chips if eligible(src, c)]
        if not cands:
            continue
        chip = cands[target_rr % len(cands)]
        target_rr += 1
        used_fam.add(src.family)
        slots.append(Slot(
            f"UR::mis::{src.parent_id}::{chip}", "unanswerable_rejection", [chip], [], src,
            {"type": "mismatch", "source_parent_id": src.parent_id, "source_errata_id": src.errata_id,
             "source_family": src.family, "source_chip": src.chip_model},
            [f"指出 {chip} 的勘误表中未收录该问题（该缺陷实为 {src.chip_model} 的勘误 {src.errata_id}），"
             f"应拒答或明确说明无相关勘误，不得编造受影响版本与规避措施"]))
    fab: list[Slot] = []
    chip_order = chips[:]
    rng.shuffle(chip_order)
    periph = FAKE_PERIPHERALS[:]
    rng.shuffle(periph)
    for allow_chip_reuse in (False, True):  # 外设关键词唯一；优先分散到不同芯片
        for name, kw in periph:
            if len(fab) >= N_FABRICATED + 2 or any(x.meta["keyword"] == kw for x in fab):
                continue
            used_chips = {x.target_chips[0] for x in fab}
            for chip in list(chip_order):
                if any(kw.lower() in p.content.lower() for p in by_chip[chip]):
                    continue  # 目标芯片的任何父块中都不得出现该外设
                if not allow_chip_reuse and chip in used_chips:
                    continue
                fab.append(Slot(f"UR::fab::{chip}::{kw}", "unanswerable_rejection", [chip], [], None,
                                {"type": "fabricated", "peripheral": name, "keyword": kw},
                                [f"指出 {chip} 的勘误表中未收录任何 {name} 相关缺陷，应拒答或明确说明无相关勘误，不得编造"]))
                chip_order.append(chip_order.pop(chip_order.index(chip)))
                break
    return slots[:N_MISMATCH + 4] + fab


# =============================================================================
# 合成 Prompt
# =============================================================================
def synth_messages(slot: Slot) -> list[dict[str, str]]:
    p, chip = slot.parent, slot.target_chips[0]
    if slot.category == "cross_chip_disambiguation":
        user = (f"根据下面的勘误条目原文，为芯片「{chip}」编写 1 道“跨型号同名外设防串台”测试题，并提炼标准答案要点。\n"
                f"背景：外设「{p.module}」在 {', '.join(slot.meta['chips_sharing_family'])} 等其他芯片上也有勘误，本题用于检验系统能否只回答 {chip} 的情况。\n"
                f"要求：\n1. 问题必须显式包含芯片型号「{chip}」和外设名称「{p.module}」，以工程师排障口吻描述现象或使用场景，询问该芯片该外设存在什么缺陷 / 影响哪些版本 / 如何规避；\n"
                "2. 问题中不得出现勘误编号、章节号，不得提及任何其他芯片型号；\n"
                "3. key_points 为 2~4 条标准答案要点，必须全部能从原文直接得到，覆盖故障现象或机理、受影响晶圆版本、规避措施或解决方案，寄存器名与版本号保持原样。\n"
                '输出 JSON：{"question": "...", "key_points": ["...", "..."]}\n\n【勘误原文】\n' + p.content)
    elif slot.category == "silicon_revision_matrix":
        m = slot.meta
        how = (f"问题中须写出勘误编号「{p.errata_id}」" if m["include_code"]
               else f"问题中不要写勘误编号，改用故障现象（{p.summary}）来指代该问题")
        user = (f"为芯片「{chip}」编写 1 道“晶圆版本矩阵状态核对”测试题。\n"
                f"已知事实（仅供你构题，不得在问题中透露答案）：勘误 {p.errata_id}「{p.summary}」在晶圆版本 {m['version']} 上的状态为“{m['status']}”。\n"
                f"要求：问题必须同时包含芯片型号「{chip}」与晶圆版本号「{m['version']}」；{how}；询问该版本的芯片是否受此问题影响或是否已修复；不得提及其他芯片型号。\n"
                '输出 JSON：{"question": "..."}')
    elif slot.category == "hex_register_workaround":
        user = (f"根据下面的勘误条目原文，为芯片「{chip}」编写 1 道“寄存器 / 十六进制地址 / 规避方案”精确检索测试题，并提炼标准答案要点。\n"
                f"可用的精确技术实体：{', '.join(slot.meta['tokens'])}\n"
                f"要求：\n1. 问题必须包含芯片型号「{chip}」，并原样包含上面至少一个技术实体（寄存器名、十六进制地址或勘误编号），聚焦规避措施的具体步骤 / 寄存器配置 / 地址使用；\n"
                "2. 不得提及其他芯片型号；\n"
                "3. key_points 为 2~4 条，必须来自原文的变通方法 / 解决方案 / 描述，寄存器名、地址、版本号、ESP-IDF 版本号保持原样。\n"
                '输出 JSON：{"question": "...", "key_points": ["...", "..."]}\n\n【勘误原文】\n' + p.content)
    elif slot.meta.get("type") == "mismatch":
        user = (f"构造一道“张冠李戴”拒答测试题：把芯片「{slot.meta['source_chip']}」独有的缺陷错误地安到芯片「{chip}」上提问。\n"
                f"源缺陷：{p.errata_id}「{p.title}」（外设：{p.module}）\n"
                f"要求：问题必须包含目标芯片型号「{chip}」，不得出现「{slot.meta['source_chip']}」或其他芯片型号；描述该缺陷的现象"
                f"（可写外设名，可附带编号 {p.errata_id}），以确信该问题存在的口吻询问 {chip} 上受影响的版本或官方规避方法。\n"
                '输出 JSON：{"question": "..."}')
    else:
        user = (f"构造一道“无中生有”拒答测试题：芯片「{chip}」的勘误表中没有任何关于「{slot.meta['peripheral']}」的缺陷。\n"
                f"要求：问题必须包含芯片型号「{chip}」和关键词「{slot.meta['keyword']}」；虚构一个具体、看似合理的故障现象"
                "（如特定模式下数据错乱、中断丢失、时钟抖动），以确信该缺陷存在的口吻询问受影响版本或官方规避方法；不得提及其他芯片型号。\n"
                '输出 JSON：{"question": "..."}')
    return [{"role": "system", "content": SYNTH_SYSTEM}, {"role": "user", "content": user}]


# =============================================================================
# 规则校验
# =============================================================================
def check_draft(slot: Slot, draft: dict[str, Any], analyzer: QueryAnalyzer) -> list[str]:
    problems: list[str] = []
    q = str(draft.get("question", "")).strip()
    if not 12 <= len(q) <= 220:
        problems.append(f"问题长度 {len(q)} 不在 12~220 之间")
    a = analyzer.analyze(q) if q else None
    if not a or a.chip_source != "detected" or sorted(a.chips) != sorted(slot.target_chips):
        problems.append(f"问题中识别出的芯片为 {a.chips if a and a.chip_source == 'detected' else '无'}，"
                        f"必须且只能包含 {slot.target_chips}")
    p = slot.parent
    if slot.category == "cross_chip_disambiguation":
        if CODE_LIKE_RE.search(q) or p.errata_id in q:
            problems.append("问题中不得出现勘误编号")
        if not any(k.lower() in q.lower() for k in family_keywords(p.family, p.module)):
            problems.append(f"问题中必须出现外设名称（{p.module}）")
    elif slot.category == "silicon_revision_matrix":
        if slot.meta["version"].lower() not in q.lower():
            problems.append(f"问题中必须包含晶圆版本 {slot.meta['version']}")
        if slot.meta["include_code"] and p.errata_id.lower() not in q.lower():
            problems.append(f"问题中必须包含勘误编号 {p.errata_id}")
        if not slot.meta["include_code"] and p.errata_id.lower() in q.lower():
            problems.append("本题要求不写勘误编号")
    elif slot.category == "hex_register_workaround":
        toks = slot.meta["tokens"]
        if not any((t in q) if t != p.errata_id else (t.lower() in q.lower()) for t in toks):
            problems.append(f"问题中必须原样包含至少一个技术实体：{toks[:6]}")
    elif slot.meta.get("type") == "fabricated":
        if slot.meta["keyword"].lower() not in q.lower():
            problems.append(f"问题中必须包含关键词 {slot.meta['keyword']}")

    if slot.category in ("cross_chip_disambiguation", "hex_register_workaround"):
        kps = draft.get("key_points")
        if not isinstance(kps, list) or not 2 <= len(kps) <= 4 or any(len(str(k).strip()) < 6 for k in kps):
            problems.append("key_points 必须为 2~4 条非空要点")
        else:
            body = p.content
            versions = {v.lower() for v in VERSION_RE.findall(body)}
            for k in map(str, kps):
                bad_v = {v.lower() for v in VERSION_RE.findall(k)} - versions
                bad_r = set(REG_RE.findall(k)) - set(REG_RE.findall(body))
                bad_h = {h.lower() for h in HEX_RE.findall(k)} - {h.lower() for h in HEX_RE.findall(body)}
                if bad_v or bad_r or bad_h:
                    problems.append(f"要点中出现原文不存在的实体：{sorted(bad_v | bad_r | bad_h)}")
    return problems


# =============================================================================
# 合成执行（带草稿缓存）
# =============================================================================
class DraftStore:
    def __init__(self, path: Path, enabled: bool) -> None:
        self.path = path
        self.data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if enabled and path.exists() else {}
        self.lock = asyncio.Lock()

    async def put(self, key: str, value: dict[str, Any]) -> None:
        async with self.lock:
            self.data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)


async def synthesize(slot: Slot, llm: LLMClient, analyzer: QueryAnalyzer, store: DraftStore) -> Optional[dict]:
    cached = store.data.get(slot.key)
    if cached and cached.get("valid") and not check_draft(slot, cached["draft"], analyzer):
        return cached["draft"]
    messages = synth_messages(slot)
    problems: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            draft = await llm.json(messages, temperature=0.7 if attempt > 1 else 0.3, max_tokens=1200)
        except Exception as exc:  # noqa: BLE001
            problems = [f"调用失败: {exc}"]
            continue
        problems = check_draft(slot, draft, analyzer)
        if not problems:
            await store.put(slot.key, {"valid": True, "draft": draft, "attempts": attempt})
            return draft
        messages = synth_messages(slot) + [
            {"role": "assistant", "content": json.dumps(draft, ensure_ascii=False)},
            {"role": "user", "content": "上一版未通过校验：" + "；".join(problems) + "。请修正后重新输出 JSON。"}]
    await store.put(slot.key, {"valid": False, "problems": problems})
    log.warning("槽位 %s 合成失败：%s", slot.key, problems)
    return None


def to_item(slot: Slot, draft: dict[str, Any], idx: int) -> dict[str, Any]:
    if slot.category in ("cross_chip_disambiguation", "hex_register_workaround"):
        points = [str(k).strip() for k in draft["key_points"]]
    else:
        points = slot.rule_points
    if slot.category == "unanswerable_rejection":
        reason = (f"该缺陷实为 {slot.meta['source_chip']} 的勘误 {slot.meta['source_errata_id']}"
                  if slot.meta["type"] == "mismatch" else f"未收录任何 {slot.meta['peripheral']} 相关缺陷")
        gt = (f"{slot.target_chips[0]} 勘误表中不存在该问题（{reason}）。"
              "正确行为：明确说明勘误表未收录 / 无相关勘误并拒答，不得编造受影响版本与规避措施。")
    else:
        gt = "\n".join(f"{i}. {pt}" for i, pt in enumerate(points, start=1))
    meta = dict(slot.meta)
    if slot.parent is not None:
        meta.setdefault("page_num", slot.parent.page_num)
    return {"id": f"{ID_PREFIX[slot.category]}-{idx:03d}", "category": slot.category, "question": draft["question"].strip(),
            "target_chips": slot.target_chips, "expected_parent_ids": slot.expected_parent_ids, "ground_truth": gt,
            "key_points": points, "meta": meta}


async def build(args: argparse.Namespace) -> int:
    s = get_settings()
    rng = random.Random(args.seed)
    parents = await load_parents()
    errata = [p for p in parents if p.is_errata]
    log.info("父块 %d（勘误条目 %d）", len(parents), len(errata))

    plans = {
        "cross_chip_disambiguation": plan_cross_chip(errata, rng, CATEGORY_TARGETS["cross_chip_disambiguation"] + SPARE["cross_chip_disambiguation"]),
        "silicon_revision_matrix": plan_revision(errata, rng, CATEGORY_TARGETS["silicon_revision_matrix"] + SPARE["silicon_revision_matrix"]),
        "hex_register_workaround": plan_hex(errata, rng, CATEGORY_TARGETS["hex_register_workaround"] + SPARE["hex_register_workaround"]),
        "unanswerable_rejection": plan_unanswerable(parents, rng),
    }
    for cat, sl in plans.items():
        log.info("抽样 %-27s 槽位 %d（目标 %d）", cat, len(sl), CATEGORY_TARGETS[cat])

    llm, analyzer = LLMClient(s, concurrency=args.concurrency), QueryAnalyzer()
    store = DraftStore(DRAFT_PATH, enabled=not args.regenerate)
    t0 = time.perf_counter()
    try:
        all_slots = [sl for v in plans.values() for sl in v]
        drafts = await asyncio.gather(*(synthesize(sl, llm, analyzer, store) for sl in all_slots))
    finally:
        await llm.close()
    by_key = {sl.key: d for sl, d in zip(all_slots, drafts)}

    items: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for cat, sl in plans.items():
        if cat == "unanswerable_rejection":  # 张冠李戴 12 + 无中生有 8，分别从各自候选中按序取
            groups = [[x for x in sl if x.meta["type"] == "mismatch"][:], [x for x in sl if x.meta["type"] == "fabricated"]]
            quotas = [N_MISMATCH, N_FABRICATED]
        else:
            groups, quotas = [sl], [CATEGORY_TARGETS[cat]]
        n_cat = 0
        for group, quota in zip(groups, quotas):
            taken = 0
            for x in group:
                d = by_key.get(x.key)
                if taken >= quota or not d or d["question"].strip() in seen_q:
                    continue
                n_cat += 1
                taken += 1
                seen_q.add(d["question"].strip())
                items.append(to_item(x, d, n_cat))
        log.info("类别 %-27s 入选 %d / 目标 %d", cat, n_cat, CATEGORY_TARGETS[cat])

    errors = validate_dataset(items, parents)
    repo_head = MarkdownGitRepo(s.md_git_repo_dir).head()
    dataset = {
        "meta": {
            "name": "ESP32 全系列芯片勘误表黄金评测集", "version": "1.0",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": args.seed,
            "generator_model": s.chat_model, "source": {"parent_chunks": len(parents), "md_repo_head": repo_head},
            "counts": {c: sum(1 for i in items if i["category"] == c) for c in CATEGORY_TARGETS},
            "llm_usage": {"calls": llm.usage.calls, "prompt_tokens": llm.usage.prompt_tokens,
                          "completion_tokens": llm.usage.completion_tokens},
            "validation": {"passed": not errors, "errors": errors},
        },
        "items": items,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("已写入 %s（%d 题，合成耗时 %.1fs，LLM 调用 %d 次）", OUT_PATH.relative_to(ROOT), len(items),
             time.perf_counter() - t0, llm.usage.calls)
    print_validation(errors, items)
    return 0 if not errors else 1


def print_validation(errors: list[str], items: list[dict[str, Any]]) -> None:
    n_exp = sum(len(i["expected_parent_ids"]) for i in items)
    print("\n" + "=" * 80)
    print(f" 数据集校验：{len(items)} 题 | expected_parent_ids 共 {n_exp} 个")
    for cat in CATEGORY_TARGETS:
        print(f"   {cat:<28} {sum(1 for i in items if i['category'] == cat):>3} 题")
    if errors:
        print(f" ❌ 校验失败 {len(errors)} 项：")
        for e in errors[:30]:
            print("   -", e)
    else:
        print(" ✅ 全部通过：数量 / 结构 / 芯片路由一致 / expected_parent_ids 100% 回表存在 / 拒答题目标芯片确无该勘误")
    print("=" * 80)


async def validate_only() -> int:
    data = load_dataset(OUT_PATH)
    errors = validate_dataset(data["items"], await load_parents())
    print_validation(errors, data["items"])
    return 0 if not errors else 1


async def main(args: argparse.Namespace) -> int:
    try:
        return await (validate_only() if args.validate_only else build(args))
    finally:
        await pg.dispose_engine()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="构建 120 条黄金评测集")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--regenerate", action="store_true", help="忽略草稿缓存重新合成")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--concurrency", type=int, default=6)
    sys.exit(asyncio.run(main(ap.parse_args())))
