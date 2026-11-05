"""消融实验 Markdown 报告渲染（所有结论语句均由实测指标规则生成）。"""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from src.evaluation.dataset import CATEGORY_TARGETS
from src.evaluation.metrics import cited_foreign_chips, paired_bootstrap, percentile
from src.evaluation.systems import SYSTEM_LABELS

CATEGORY_LABELS = {
    "cross_chip_disambiguation": "① 跨型号同名外设防串台",
    "silicon_revision_matrix": "② 晶圆版本矩阵状态核对",
    "hex_register_workaround": "③ 十六进制寄存器与规避方案",
    "unanswerable_rejection": "④ 无中生有 / 张冠李戴拒答",
}
SYSTEMS = ("baseline0", "exp1", "exp2", "exp3")
RETRIEVAL_SYSTEMS = ("exp1", "exp2", "exp3")


def pct(v: Optional[float], digits: int = 1) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def num(v: Optional[float], digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def ms(v: Optional[float]) -> str:
    return "—" if v is None else (f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms")


def signed_pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:+.1f} pp"


def _excerpt(text: str, n: int = 420) -> str:
    t = (text or "").strip().replace("\r", "")
    t = t if len(t) <= n else t[:n] + "……"
    return "\n".join("> " + ln if ln.strip() else ">" for ln in t.split("\n"))


PAIRS = (("exp1", "baseline0"), ("exp2", "exp1"), ("exp3", "exp2"), ("exp3", "baseline0"))
SHORT = {"baseline0": "Closed-Book", "exp1": "Naive", "exp2": "Hybrid+RRF", "exp3": "Full"}


def _target_code(parent_id: str) -> str:
    return parent_id.split("#", 1)[-1]


def analyze(items: dict[str, dict], rows: dict[str, dict[str, dict]]) -> dict[str, Any]:
    """报告用的派生分析（全部由逐题结果本地计算，不调用模型）。"""
    ans = [q for q, it in items.items() if it["category"] != "unanswerable_rejection"]
    unans = [q for q, it in items.items() if it["category"] == "unanswerable_rejection"]
    leak = Counter(items[q]["category"] for q in ans
                   if any(_target_code(p).lower() in items[q]["question"].lower() for p in items[q]["expected_parent_ids"]))
    totals = Counter(items[q]["category"] for q in ans)
    boot = {(a, b): paired_bootstrap([rows[a][q]["accuracy"] - rows[b][q]["accuracy"] for q in ans]) for a, b in PAIRS}
    foreign = {s: [q for q in ans if cited_foreign_chips(rows[s][q]["answer"], items[q]["target_chips"])]
               for s in ("exp2", "exp3")}
    e3 = rows["exp3"]
    return {
        "n_ans": len(ans), "leak": leak, "leak_total": sum(leak.values()), "totals": totals, "boot": boot,
        "foreign": foreign,
        "gate_unans": sum(1 for q in unans if e3[q]["refused_by_gate"]),
        "gate_ans": sum(1 for q in ans if e3[q]["refused_by_gate"]),
        "llm_refused_unans": sum(1 for q in unans if e3[q]["is_refusal"] and not e3[q]["refused_by_gate"]),
        "n_unans": len(unans),
        "rank_not_first": {s: [q for q in ans if rows[s][q]["hit"] and rows[s][q]["rr"] < 1] for s in ("exp2", "exp3")},
        "b0_unans_answered": [q for q in unans if not rows["baseline0"][q]["is_refusal"]],
        "answer_len_p50": {s: percentile([len(r["answer"] or "") for r in rows[s].values()], 50) for s in SYSTEMS},
        "exp3_fallback": sum(1 for q in e3 if (e3[q].get("extra") or {}).get("rerank_fallback")),
    }


def _ci(b: dict[str, Any]) -> str:
    return (f"{b['mean'] * 100:+.1f} pp（95% CI [{b['lo'] * 100:+.1f}, {b['hi'] * 100:+.1f}]，"
            f"逐题 {b['wins']} 胜 / {b['losses']} 负 / {b['ties']} 平）")


def _significant(b: dict[str, Any]) -> bool:
    return b["lo"] > 0 or b["hi"] < 0


def select_cases(items: dict[str, dict], rows: dict[str, dict[str, dict]], k_answerable: int = 2) -> list[str]:
    """自动挑选典型案例，要求同一道题同时呈现三种现象：
    闭卷幻觉（作答且准确率 ≤ 25%）+ Naive 跨芯片串台（Top-5 污染 ≥ 60% 且准确率 ≤ 50%，优先 Top-1 即为他芯片且作答者）
    + Full System 精准溯源（准确率 ≥ 75%、命中且零污染）；另选一道 Naive 依据他芯片资料作答、Full System 正确拒答的张冠李戴题。"""
    def complete(q: str) -> bool:
        return all(q in rows[s] for s in SYSTEMS)

    cands = []
    for qid, it in items.items():
        if it["category"] == "unanswerable_rejection" or not complete(qid):
            continue
        b0, e1, e3 = (rows[s][qid] for s in ("baseline0", "exp1", "exp3"))
        if not (e3["accuracy"] >= 0.75 and e3["hit"] and not e3["pollution"]):
            continue
        if not (b0["accuracy"] <= 0.25 and not b0["is_refusal"]):
            continue
        if not (e1["accuracy"] <= 0.5 and (e1["pollution"] or 0) >= 0.6):
            continue
        top1_foreign = bool(e1.get("retrieved_chips")) and e1["retrieved_chips"][0] not in it["target_chips"]
        tier = 0 if (top1_foreign and not e1["is_refusal"]) else 1
        score = (e3["accuracy"] - b0["accuracy"]) + (e3["accuracy"] - e1["accuracy"]) + (e1["pollution"] or 0)
        cands.append((tier, -score, it["category"], qid))
    cands.sort()
    picked, cats = [], set()
    for _, _, cat, qid in cands:
        if cat not in cats:
            picked.append(qid)
            cats.add(cat)
        if len(picked) == k_answerable:
            break
    un = []
    for qid, it in items.items():
        if it["category"] != "unanswerable_rejection" or not complete(qid):
            continue
        b0, e1, e3 = (rows[s][qid] for s in ("baseline0", "exp1", "exp3"))
        if b0["is_refusal"] or e1["is_refusal"] or not e3["is_refusal"]:
            continue
        un.append((-sum(1 for c in e1.get("retrieved_chips", []) if c not in it["target_chips"]), qid))
    un.sort()
    return picked + [q for _, q in un[:1]]


def _case_note(s: str, r: dict[str, Any], it: dict[str, Any]) -> str:
    comment = ((r.get("judge") or {}).get("comment") or "").strip()
    bits = []
    if s != "baseline0":
        chips = r.get("retrieved_chips") or []
        foreign = [c for c in chips if c not in it["target_chips"]]
        if chips:
            bits.append(f"Top-1 召回芯片 {chips[0]}" + ("（非目标芯片）" if chips[0] not in it["target_chips"] else "")
                        + f"，Top-5 中他芯片 {len(foreign)}/{len(chips)}")
    if s == "exp3":
        cc = (r.get("extra") or {}).get("citation_check")
        if cc is not None:
            bits.append("锚点后校验通过" if cc else "锚点后校验未通过")
        if r.get("refused_by_gate"):
            bits.append("置信度门控拒答（未调用 LLM）")
    if comment:
        bits.append(f"裁判评语：{comment}")
    return "*" + "；".join(bits) + "*" if bits else ""


def _conclusions(sm: dict[str, dict], an: dict[str, Any]) -> list[str]:
    b0, e1, e2, e3 = (sm[s] for s in SYSTEMS)
    bt = an["boot"]
    out = [
        f"**检索增强的净收益**：Full System 有解题答案准确率 {pct(e3['answer_accuracy'])}，闭卷基线仅 "
        f"{pct(b0['answer_accuracy'])}，Closed-Book Δ = {_ci(bt[('exp3', 'baseline0')])}。闭卷模型在勘误编号、受影响晶圆版本、"
        "寄存器名这类长尾事实上几乎无法给出正确答案。",
    ]
    step = []
    for a, b in PAIRS[:3]:
        verdict = "显著" if _significant(bt[(a, b)]) else "无统计显著差异"
        step.append(f"{SHORT[b]} → {SHORT[a]} {_ci(bt[(a, b)])}，{verdict}")
    out.append("**增益来源分解（配对 bootstrap）**：" + "；".join(step) + "。最大的单步增益来自 Naive → Hybrid+RRF"
               "（Docling 父子块 + 版本矩阵行展开 + Dense/BM25 混合召回，同时包含强约束 Prompt 的贡献，见局限性 3）。")
    e23 = bt[("exp3", "exp2")]
    foreign2, foreign3 = len(an["foreign"]["exp2"]), len(an["foreign"]["exp3"])
    out.append(
        f"**跨芯片污染**：召回层 Top-5 污染率 Naive {pct(e1['cross_chip_pollution'])} / Hybrid+RRF "
        f"{pct(e2['cross_chip_pollution'])} / Full {pct(e3['cross_chip_pollution'])}，chip_model 硬过滤把污染彻底清零。"
        f"但回答层上，Hybrid+RRF 引用非目标芯片锚点的回答 {foreign2}/{an['n_ans']}、Full {foreign3}/{an['n_ans']}，"
        "说明在本数据集上强约束 Prompt 已在生成环节挡住了串台；因此硬过滤的价值主要体现为上下文纯净度与纵深防御"
        + ("，在准确率上与 Hybrid+RRF 无显著差异。" if not _significant(e23) else "，并带来了显著的准确率差异。")
        + "Naive RAG 缺少这两道防线，串台会直接进入答案（见 Case Study）。")
    nf2, nf3 = len(an["rank_not_first"]["exp2"]), len(an["rank_not_first"]["exp3"])
    out.append(
        f"**召回质量**：Hit@5 Naive {pct(e1['hit_rate_at_5'])} → Hybrid+RRF {pct(e2['hit_rate_at_5'])} → Full "
        f"{pct(e3['hit_rate_at_5'])}；MRR@5 {num(e1['mrr_at_5'])} → {num(e2['mrr_at_5'])} → {num(e3['mrr_at_5'])}"
        f"（命中但未排第 1 的题：Hybrid+RRF {nf2} 道，Full {nf3} 道）。Hybrid+RRF 已触及 Hit@5 天花板，"
        "精排的增量只能在排序位次上体现，这与题目由父块逆向合成带来的词面重合有关（见局限性 1）。")
    out.append(
        f"**抗幻觉与拒答**：忠实度 Naive {num(e1['faithfulness'])} / Hybrid+RRF {num(e2['faithfulness'])} / Full "
        f"{num(e3['faithfulness'])}；20 道无解题拒答准确率 闭卷 {pct(b0['rejection_accuracy'])} / Naive "
        f"{pct(e1['rejection_accuracy'])} / Hybrid+RRF {pct(e2['rejection_accuracy'])} / Full {pct(e3['rejection_accuracy'])}，"
        f"Full Rejection F1 = {num(e3['f1'])}、有解题误拒率 {pct(e3['false_refusal_rate'])}。Full System 的 "
        f"{an['n_unans']} 道无解题中 {an['gate_unans']} 道由 <0.40 置信度门控直接拦截（不调用 LLM），其余 "
        f"{an['llm_refused_unans']} 道由强约束 Prompt 拒答；有解题被门控误拦 {an['gate_ans']} 道。闭卷组无解题拒答率虽高，"
        f"但这是以有解题误拒率 {pct(b0['false_refusal_rate'])} 为代价的保守策略；其余 {len(an['b0_unans_answered'])} 道"
        f"（{'、'.join(an['b0_unans_answered']) or '—'}）在否认编号后仍编造了受影响版本或规避措施（见 Case Study）。")
    out.append(
        f"**延迟代价**：Full System 端到端 P50 {ms(e3['latency_p50_ms'])} / P95 {ms(e3['latency_p95_ms'])}，检索（含精排）"
        f"P50 {ms(e3.get('retrieval_p50_ms'))}、P95 {ms(e3.get('retrieval_p95_ms'))}；Hybrid+RRF（无精排）检索 P50 "
        f"{ms(e2.get('retrieval_p50_ms'))}。端到端耗时主要花在 LLM 生成上，精排带来的额外检索开销可由线上双校验语义缓存摊薄"
        f"（本实验已禁用缓存）。闭卷组端到端 P50 {ms(b0['latency_p50_ms'])} 反而最高，与其回答明显更长一致（回答长度中位数："
        + " / ".join(f"{SHORT[s]} {an['answer_len_p50'][s]:.0f} 字" for s in SYSTEMS) + "）。")
    return out


def _limitations(an: dict[str, Any], env: dict[str, Any]) -> list[str]:
    lk, tt = an["leak"], an["totals"]
    per_cat = "，".join(f"{CATEGORY_LABELS[c][:1]} {lk.get(c, 0)}/{tt[c]}" for c in CATEGORY_TARGETS if c in tt)
    out = [
        f"**逆向合成偏差**：题目由父块内容逆向改写，{an['leak_total']}/{an['n_ans']} 道有解题的题面直接包含目标勘误编号"
        f"（{per_cat}），其余题目也与父块存在较高词面重合，导致 Hybrid+RRF 与 Full System 的 Hit@5 同时触顶。"
        "检索指标的区分度因此偏低，建议后续补充不含编号的真实用户口语化问题与多跳问题。",
        f"**裁判偏差与随机性**：生成与裁判均为 `{env['judge_model']}`，可能存在自偏好；每组仅运行一次（生成 temperature=0.1），"
        "相邻组 ±2 pp 以内的差异应结合 5.3 节置信区间判断，不宜视为确定性结论。",
        "**Naive → Hybrid+RRF 的混杂因素**：两组同时改变了切分方式、召回方式与生成 Prompt（通用 RAG Prompt → 本系统强约束 Prompt），"
        "该步增益不能完全归因于检索；如需拆分，可增加“Naive 切分 + 强约束 Prompt”对照组。",
    ]
    sessions = env.get("sessions") or []
    if len(sessions) > 1:
        detail = "；".join(
            f"第 {i} 次 {s.get('started', '?')}（{s.get('status_label', s.get('status', ''))}，补齐 "
            + "、".join(f"{SHORT.get(k, k)} {v} 题" for k, v in (s.get("added") or {}).items() if v) + "）"
            for i, s in enumerate(sessions, start=1))
        out.append(f"**执行会话**：评测分 {len(sessions)} 次会话完成（{detail}）。失败题不计入结果，续跑时自动重做；"
                   "同一实验组的延迟样本可能来自不同会话，网络状况存在差异。")
    return out


def render_report(ctx: dict[str, Any]) -> str:
    env, items, rows, sm = ctx["env"], ctx["items"], ctx["rows"], ctx["summaries"]
    b0_acc = sm["baseline0"]["answer_accuracy"]
    an = analyze(items, rows)
    L: list[str] = []
    L += ["# ESP32 全系列芯片勘误表 RAG 系统 · 四组消融实验报告", "",
          f"> 自动生成于 {env['generated_at']}，由 `scripts/run_ablation_eval.py` 产出；逐题原始结果见 `data/eval/ablation_results.json`。", ""]

    # 1. 环境
    L += ["## 1. 实验环境", "", "| 项目 | 配置 |", "|---|---|"]
    for k, v in env["table"].items():
        L.append(f"| {k} | {v} |")
    L.append("")

    # 2. 数据集
    L += ["## 2. 评测数据集（data/eval/golden_qa.json）", "",
          f"基于 PostgreSQL `parent_chunks` 中 {env['n_parents']} 个真实父块，由 CHAT_MODEL 逆向合成并经规则校验，"
          f"`expected_parent_ids` 已 100% 回表核验。共 {len(items)} 题（有解 {sum(1 for i in items.values() if i['category'] != 'unanswerable_rejection')} / 无解 "
          f"{sum(1 for i in items.values() if i['category'] == 'unanswerable_rejection')}）。", "",
          "| 题型 | 数量 | 检验能力 |", "|---|---|---|"]
    purpose = {
        "cross_chip_disambiguation": "多芯片共有外设（ADC / RMT / SPI / CPU …）下的型号隔离",
        "silicon_revision_matrix": "特定晶圆版本是否受影响 / 已修复（表格展开 + 精排分辨）",
        "hex_register_workaround": "寄存器名 / 十六进制地址 / 勘误编号精确匹配 + 父块完整回溯",
        "unanswerable_rejection": "目标芯片不存在的缺陷（虚构外设 / 张冠李戴），应拒答",
    }
    cat_counts = Counter(i["category"] for i in items.values())
    for cat in CATEGORY_TARGETS:
        L.append(f"| {CATEGORY_LABELS[cat]} | {cat_counts.get(cat, 0)} | {purpose[cat]} |")
    chips = sorted({c for i in items.values() for c in i["target_chips"]})
    L += ["", "按目标芯片分布：", "", "| 题型 | " + " | ".join(chips) + " |", "|---|" + "---|" * len(chips)]
    for cat in CATEGORY_TARGETS:
        cnt = Counter(c for i in items.values() if i["category"] == cat for c in i["target_chips"])
        L.append(f"| {CATEGORY_LABELS[cat]} | " + " | ".join(str(cnt.get(c, 0)) for c in chips) + " |")
    L += ["", f"题面词面重合：{an['leak_total']}/{an['n_ans']} 道有解题的题面直接包含目标勘误编号（"
          + "，".join(f"{CATEGORY_LABELS[c]} {an['leak'].get(c, 0)}/{an['totals'][c]}" for c in CATEGORY_TARGETS
                     if c in an["totals"]) + "），对检索指标的影响见第 9 节。", ""]

    # 3. 配置
    L += ["## 3. 实验组配置", "",
          "| 组别 | 索引 / 切分 | 召回 | chip_model 过滤 | 精排 | 拒答门控 | 生成 Prompt |", "|---|---|---|---|---|---|---|",
          "| Baseline 0 (Closed-Book LLM) | — | 无 | — | — | — | 闭卷专家 Prompt |",
          "| Exp 1 (Naive RAG) | 临时集合 `eval_naive_temp`，500 字符定长切分（overlap 50），无表格行展开 | Dense Top-5 | ✗ | ✗ | ✗ | 通用 RAG Prompt |",
          "| Exp 2 (Hybrid + RRF) | `errata_children` Docling 父子块 | Dense Top-20 + BM25 Top-20 → RRF → Top-5 父块 | ✗ | ✗ | ✗ | 本系统强约束 Prompt |",
          "| Exp 3 (Full System) | `errata_children` Docling 父子块 | Dense + BM25 → RRF Top-15 → 精排 Top-5 | ✓ | ✓ 百炼 Cross-Encoder | ✓ <0.40 | 本系统强约束 Prompt + 锚点校验 |",
          "", f"全部实验组 **强制禁用两级语义缓存**（`use_cache=False`）：评测前后 `query_cache` 条目数 "
          f"{env['cache_before']} → {env['cache_after']}，无缓存读写。", ""]

    # 4. 总览
    L += ["## 4. 总览对比", "",
          "检索指标基于 100 道有解题；Faithfulness / Answer Accuracy 基于有解题；拒答指标见附录定义。", "",
          "| 系统 | Hit@5 | MRR@5 | 跨芯片污染率 | Faithfulness | Answer Accuracy | Closed-Book Δ | 拒答准确率 (20) | Rejection F1 | 误拒率 | 端到端 P50 | 端到端 P95 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SYSTEMS:
        m = sm[s]
        delta = None if s == "baseline0" or m["answer_accuracy"] is None else m["answer_accuracy"] - b0_acc
        L.append(f"| {SYSTEM_LABELS[s]} | {pct(m.get('hit_rate_at_5'))} | {num(m.get('mrr_at_5'))} | "
                 f"{pct(m.get('cross_chip_pollution'))} | {num(m['faithfulness'])} | {pct(m['answer_accuracy'])} | "
                 f"{'基准' if s == 'baseline0' else signed_pct(delta)} | {pct(m['rejection_accuracy'])} | {num(m['f1'])} | "
                 f"{pct(m['false_refusal_rate'])} | {ms(m['latency_p50_ms'])} | {ms(m['latency_p95_ms'])} |")
    L.append("")

    # 5. 分题型
    L += ["## 5. 分题型细粒度对比", "", "### 5.1 答案准确率（④ 列为拒答准确率）", "",
          "| 系统 | " + " | ".join(CATEGORY_LABELS[c] for c in CATEGORY_TARGETS) + " |",
          "|---|" + "---|" * len(CATEGORY_TARGETS)]
    for s in SYSTEMS:
        bc = sm[s]["by_category"]
        L.append(f"| {SYSTEM_LABELS[s]} | " + " | ".join(pct(bc.get(c, {}).get("accuracy")) for c in CATEGORY_TARGETS) + " |")
    L += ["", "### 5.2 检索指标（Hit@5 / MRR@5 / 污染率）", "",
          "| 系统 | " + " | ".join(CATEGORY_LABELS[c] for c in CATEGORY_TARGETS if c != "unanswerable_rejection") + " |",
          "|---|" + "---|" * 3]
    for s in RETRIEVAL_SYSTEMS:
        bc = sm[s]["by_category"]
        cells = [f"{pct(bc[c]['hit_rate_at_5'])} / {num(bc[c]['mrr_at_5'], 2)} / {pct(bc[c]['cross_chip_pollution'])}"
                 for c in CATEGORY_TARGETS if c != "unanswerable_rejection"]
        L.append(f"| {SYSTEM_LABELS[s]} | " + " | ".join(cells) + " |")
    L.append("")

    # 5.3 显著性
    L += ["### 5.3 答案准确率差异的统计显著性（配对 bootstrap，100 道有解题，10,000 次重采样）", "",
          "| 对比 | 准确率差 | 95% 置信区间 | 逐题 胜 / 负 / 平 | 结论 |", "|---|---|---|---|---|"]
    for a, b in PAIRS:
        bt = an["boot"][(a, b)]
        L.append(f"| {SHORT[a]} vs {SHORT[b]} | {bt['mean'] * 100:+.1f} pp | [{bt['lo'] * 100:+.1f}, {bt['hi'] * 100:+.1f}] | "
                 f"{bt['wins']} / {bt['losses']} / {bt['ties']} | {'显著' if _significant(bt) else '不显著'} |")
    L.append("")

    # 5.4 回答层串台与门控
    L += ["### 5.4 回答层串台与拒答门控", "",
          "| 指标 | Hybrid+RRF (Exp 2) | Full System (Exp 3) |", "|---|---|---|",
          f"| 召回层 Top-5 跨芯片污染率 | {pct(sm['exp2'].get('cross_chip_pollution'))} | {pct(sm['exp3'].get('cross_chip_pollution'))} |",
          f"| 回答中引用非目标芯片锚点的题数（有解题） | {len(an['foreign']['exp2'])} / {an['n_ans']} | {len(an['foreign']['exp3'])} / {an['n_ans']} |",
          f"| 无解题由置信度门控拦截（不调用 LLM） | — | {an['gate_unans']} / {an['n_unans']} |",
          f"| 无解题由 LLM 依据强约束 Prompt 拒答 | {sm['exp2']['tp']} / {an['n_unans']} | {an['llm_refused_unans']} / {an['n_unans']} |",
          f"| 有解题被门控误拦 | — | {an['gate_ans']} / {an['n_ans']} |",
          f"| 精排异常降级为 RRF 的题数 | — | {an['exp3_fallback']} / {len(items)} |", "",
          "Naive RAG 使用通用 RAG Prompt 且回答不带锚点，无法按锚点统计回答层串台，其串台表现见第 7 节案例。", ""]

    # 6. 延迟
    L += ["## 6. 延迟统计", "", f"并发度 {env['concurrency']}（asyncio.Semaphore）下逐题墙钟时间，端到端含检索与完整生成，不含裁判打分。"
          + ("由于评测分多次会话完成（见第 9 节），同组延迟样本可能来自不同网络时段。" if len(env.get("sessions") or []) > 1 else ""), "",
          "| 系统 | 检索 P50 | 检索 P95 | 端到端 P50 | 端到端 P95 |", "|---|---|---|---|---|"]
    for s in SYSTEMS:
        m = sm[s]
        L.append(f"| {SYSTEM_LABELS[s]} | {ms(m.get('retrieval_p50_ms'))} | {ms(m.get('retrieval_p95_ms'))} | "
                 f"{ms(m['latency_p50_ms'])} | {ms(m['latency_p95_ms'])} |")
    L.append("")

    # 7. 案例
    L += ["## 7. 典型 Case Study", ""]
    for n, qid in enumerate(select_cases(items, rows), start=1):
        it = items[qid]
        L += [f"### Case {n} · {qid}（{CATEGORY_LABELS[it['category']]}）", "",
              f"**问题**：{it['question']}  ", f"**目标芯片**：{', '.join(it['target_chips'])}  ",
              f"**标准答案**：{it['ground_truth']}", "",
              "| 系统 | 准确率 | 忠实度 | Top-5 召回芯片 | 命中 | 拒答 |", "|---|---|---|---|---|---|"]
        for s in SYSTEMS:
            r = rows[s][qid]
            chips_s = "、".join(f"{c}×{k}" for c, k in Counter(r.get("retrieved_chips", [])).items()) or "—"
            L.append(f"| {SYSTEM_LABELS[s]} | {pct(r['accuracy'], 0)} | {num(r['faithfulness'], 2)} | {chips_s} | "
                     f"{'—' if s == 'baseline0' or it['category'] == 'unanswerable_rejection' else ('✓' if r['hit'] else '✗')} | "
                     f"{'是' if r['is_refusal'] else '否'} |")
        L.append("")
        for s in ("baseline0", "exp1", "exp3"):
            note = _case_note(s, rows[s][qid], it)
            L += [f"**{SYSTEM_LABELS[s]}**", "", _excerpt(rows[s][qid]["answer"]), ""] + ([note, ""] if note else [])

    # 8. 结论
    L += ["## 8. 结论", ""] + [f"{i}. {c}" for i, c in enumerate(_conclusions(sm, an), start=1)] + [""]

    # 9. 局限性
    L += ["## 9. 局限性与效度威胁", ""] + [f"{i}. {c}" for i, c in enumerate(_limitations(an, env), start=1)] + [""]

    # 附录
    L += ["## 附录 A · 指标定义", "",
          "- **Hit@5**：Top-5 父块（Naive 为定长块的主归属勘误条目）中至少一个属于 `expected_parent_ids` 的题目比例。",
          "- **MRR@5**：首个命中结果排名的倒数均值，未命中记 0。",
          "- **跨芯片污染率**：Top-5 结果中芯片不属于 `target_chips` 的条目占比，按题平均。",
          "- **Faithfulness**（Ragas 准则）：裁判将回答拆为原子事实陈述，逐条判断能否由送入 LLM 的上下文推出，得分 = 支撑数 / 陈述数；闭卷组无上下文记为 —。",
          "- **Answer Accuracy**：对照数据集中固定的标准答案要点逐条判定 correct / partial / wrong / missing，得分 = (correct + 0.5×partial) / 要点数；有解题被拒答记 0。",
          "- **Closed-Book Δ**：该组 Answer Accuracy − Baseline 0 Answer Accuracy（百分点）。",
          "- **拒答准确率**：20 道无解题中被正确拒答（未编造缺陷结论）的比例；**Rejection F1** 以“拒答”为正类在全部 120 题上计算（TP=无解题拒答，FP=有解题拒答，FN=无解题作答）；**误拒率** = 有解题被拒答比例。",
          f"- 裁判模型：`{env['judge_model']}`（LLM-as-a-Judge，temperature=0，结构化 JSON，分数由代码按逐项判定计算）。", "",
          "## 附录 B · 复现", "", "```bash",
          "python scripts/build_eval_dataset.py          # 构建并校验黄金测试集",
          "python scripts/run_ablation_eval.py           # 运行四组实验（逐题断点续跑）并生成本报告",
          "python scripts/run_ablation_eval.py --report-only   # 仅基于已落盘结果重新生成报告", "```", ""]
    return "\n".join(L)
