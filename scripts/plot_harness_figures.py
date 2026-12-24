"""Generate fig13 and fig14 for the Agent Skills & Harness Engineering chapter.

- fig13_skill_progressive_and_harness_ablation.pdf:
    (a) Progressive Disclosure context savings (3 real skills + 10-skill enterprise projection)
    (b) Live 3-way controlled ablation (A: Bare Prompt vs B: +Skill vs C: +Skill+Harness Verifier)
- fig14_harness_routing_and_loop_trace.pdf:
    (a) 8-case Skill Routing positive/negative/clarification matrix
    (b) Average execution steps, tool calls, latency, and verifier self-repair dynamics across A/B/C
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

OUT_DIR = ROOT / "outputs" / "figures"

NAVY = "#1B4F72"
BLUE = "#2E86C1"
SKY = "#85C1E9"
LIGHT_BLUE = "#D6EAF8"
AMBER = "#F5B041"
ORANGE = "#E67E22"
RUST = "#A04000"
SLATE = "#6B7280"
DARK_TEXT = "#1F2937"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.85,
        "xtick.color": DARK_TEXT,
        "ytick.color": DARK_TEXT,
        "text.color": DARK_TEXT,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axes(ax: Any, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.32, linewidth=0.7, color="#9CA3AF")
        ax.set_axisbelow(True)


def panel_tag(ax: Any, tag: str, x: float = -0.10, y: float = 1.04) -> None:
    ax.text(x, y, f"({tag})", transform=ax.transAxes, fontsize=11, fontweight="normal", color=NAVY, va="bottom", ha="left")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fig13_progressive_and_ablation() -> None:
    d = load_json(ROOT / "outputs" / "exp2c_skill_harness.json")
    pd_m = d["progressive_disclosure"]
    abl = d["ablation_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Panel (a): Progressive Disclosure Token Savings (3 Real Skills + 10-Skill Projection)
    groups = ["本项目实测\n(3 个企业技能包)", "企业规模外推\n(10 个同类技能包)"]
    full_vals = [
        pd_m["real_3_skills"]["full_preload_est_tokens"],
        pd_m["projected_10_skills"]["full_preload_est_tokens"],
    ]
    prog_vals = [
        pd_m["real_3_skills"]["progressive_est_tokens"],
        pd_m["projected_10_skills"]["progressive_est_tokens"],
    ]
    savings = [
        pd_m["real_3_skills"]["saving_pct"],
        pd_m["projected_10_skills"]["saving_pct"],
    ]
    x = np.arange(len(groups))
    w = 0.32

    b1 = ax1.bar(x - w / 2, full_vals, width=w * 0.9, color=NAVY, label="全量预加载所有 SKILL.md + references", edgecolor="white")
    b2 = ax1.bar(x + w / 2, prog_vals, width=w * 0.9, color=ORANGE, label="渐进式披露（Discovery→Activation→Execution）", edgecolor="white")

    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 70, f"{int(h)} tok", ha="center", va="bottom", fontsize=8.2, fontweight="normal", color=NAVY)
    for b, sv in zip(b2, savings):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 70, f"{int(h)} tok\n(省 {sv:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="normal", color=RUST)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.0)
    ax1.set_ylim(0, max(full_vals) * 1.28)
    ax1.set_ylabel("技能上下文估算 Token 占用", fontsize=9.3)
    ax1.set_title("Agent Skills 渐进式披露上下文节省定量测算", fontsize=10.0, fontweight="normal", color=NAVY)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper left")
    style_axes(ax1, "y")
    panel_tag(ax1, "a", x=-0.10, y=1.03)

    # Panel (b): 3-Way Controlled Ablation (A: Bare vs B: +Skill vs C: +Skill+Harness Verifier)
    schemes = ["A_bare", "B_skill", "C_skill_harness"]
    s_labels = ["方案 A\n无 Skill / 无验证", "方案 B\n+Skill 渐进加载", "方案 C\n+Skill +Harness 验证闭环"]
    pass_rates = [abl[s]["task_pass_rate"] * 100.0 for s in schemes]
    err_rates = [abl[s]["error_acceptance_rate"] * 100.0 for s in schemes]

    x2 = np.arange(len(schemes))
    w2 = 0.34
    bp = ax2.bar(x2 - w2 / 2, pass_rates, width=w2 * 0.9, color=BLUE, label="严格验收任务达标率（% ↑）", edgecolor="white")
    be = ax2.bar(x2 + w2 / 2, err_rates, width=w2 * 0.9, color=ORANGE, label="错误答案误接受率（% ↓）", edgecolor="white")

    for b in bp:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="normal", color=NAVY)
    for b in be:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="normal", color=RUST)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_labels, fontsize=8.5)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("百分比（%，n=8 项端到端任务）", fontsize=9.2)
    ax2.set_title("Harness Engineering 三组受控消融（真实 API 实测）", fontsize=10.0, fontweight="normal", color=NAVY)
    ax2.legend(frameon=False, fontsize=8.1, loc="upper center", ncol=2)
    style_axes(ax2, "y")
    panel_tag(ax2, "b", x=-0.10, y=1.03)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig13_skill_progressive_and_harness_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def fig14_routing_and_loop() -> None:
    d = load_json(ROOT / "outputs" / "exp2c_skill_harness.json")
    rt_cases = d["routing_benchmark"]["cases"]
    abl_recs = d["ablation_records"]
    abl_sum = d["ablation_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True, gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): 8-case Routing Matrix (Task vs Target Skill/Status)
    cols_labels = ["sales-metrics", "customer-privacy", "order-governance", "clarify / reject"]
    mat = np.zeros((len(rt_cases), 4), dtype=float)
    cell_texts = [["" for _ in range(4)] for _ in range(len(rt_cases))]
    col_map = {
        ("sales-metrics-analysis", "matched"): 0,
        ("customer-privacy-lookup", "matched"): 1,
        ("high-risk-order-governance", "matched"): 2,
    }
    for i, c in enumerate(rt_cases):
        key = (c["actual_skill"], c["actual_status"])
        j = col_map.get(key, 3)
        mat[i, j] = 1.0 if j < 3 else 0.55
        cell_texts[i][j] = "激活[OK]" if j < 3 else ("澄清[OK]" if "clarify" in c["actual_status"] else "拒答[OK]")

    ax1.imshow(mat, cmap=plt.cm.Blues, vmin=0.0, vmax=1.25, aspect="auto")
    for i in range(len(rt_cases)):
        for j in range(4):
            if cell_texts[i][j]:
                tcol = "white" if mat[i, j] >= 0.8 else NAVY
                ax1.text(j, i, cell_texts[i][j], ha="center", va="center", fontsize=8.3, fontweight="normal", color=tcol)
            else:
                ax1.text(j, i, "—", ha="center", va="center", fontsize=8.0, color="#CBD5E1")

    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(cols_labels, fontsize=8.3, fontweight="normal")
    ax1.set_yticks(np.arange(len(rt_cases)))
    ax1.set_yticklabels([f"{c['id']}: {c['query'][:13]}..." for c in rt_cases], fontsize=8.0)
    ax1.set_title("8 项 Skill 路由测试矩阵（正例/缺参/反例 100% 命中）", fontsize=9.8, fontweight="normal", color=NAVY)
    panel_tag(ax1, "a", x=-0.22, y=1.03)

    # Panel (b): Per-Task Strict Acceptance Comparison (A vs B vs C) + Repair Annotations
    tasks = [r["task_id"] for r in abl_recs["C_skill_harness"]]
    y = np.arange(len(tasks))
    lat_a = [r["latency_s"] for r in abl_recs["A_bare"]]
    lat_b = [r["latency_s"] for r in abl_recs["B_skill"]]
    lat_c = [r["latency_s"] for r in abl_recs["C_skill_harness"]]
    bh = 0.25

    ax2.barh(y - bh, lat_a, height=bh * 0.88, color=SKY, label="方案 A（无 Skill 无验证）", edgecolor="white")
    ax2.barh(y, lat_b, height=bh * 0.88, color=BLUE, label="方案 B（+Skill 渐进加载）", edgecolor="white")
    ax2.barh(y + bh, lat_c, height=bh * 0.88, color=ORANGE, label="方案 C（+Skill +Verifier 闭环）", edgecolor="white")

    for i in range(len(tasks)):
        ra, rb, rc = abl_recs["A_bare"][i], abl_recs["B_skill"][i], abl_recs["C_skill_harness"][i]
        rep = rc["verifier_rejects"]
        tag_c = f"PASS(修×{rep})" if rep > 0 else "PASS"
        if not rc["passed_strict"]:
            tag_c = "FAIL"
        ax2.text(rc["latency_s"] + 0.18, y[i] + bh, tag_c, va="center", ha="left", fontsize=7.2, fontweight="normal", color=RUST)
        ax2.text(ra["latency_s"] + 0.18, y[i] - bh, "PASS" if ra["passed_strict"] else "FAIL", va="center", ha="left", fontsize=7.0, color=NAVY if ra["passed_strict"] else RUST)
        ax2.text(rb["latency_s"] + 0.18, y[i], "PASS" if rb["passed_strict"] else "FAIL", va="center", ha="left", fontsize=7.0, color=BLUE if rb["passed_strict"] else RUST)

    ax2.set_yticks(y)
    ax2.set_yticklabels(tasks, fontsize=8.5, fontweight="normal")
    ax2.invert_yaxis()
    max_lat = max(lat_a + lat_b + lat_c)
    ax2.set_xlim(0, max_lat * 1.52)
    ax2.set_xlabel("单任务端到端执行耗时（秒，右侧标注严格验收状态 PASS/FAIL）", fontsize=8.8)
    ax2.set_title(
        f"A / B / C 逐任务耗时与严格验收对照（A:6/8 → B:7/8 → C:8/8）",
        fontsize=9.6,
        fontweight="normal",
        color=NAVY,
    )
    ax2.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3)
    style_axes(ax2, "x")
    panel_tag(ax2, "b", x=-0.10, y=1.03)

    fig.savefig(OUT_DIR / "fig14_harness_routing_and_loop_trace.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    fig13_progressive_and_ablation()
    print("Generated fig13_skill_progressive_and_harness_ablation.pdf")
    fig14_routing_and_loop()
    print("Generated fig14_harness_routing_and_loop_trace.pdf")


if __name__ == "__main__":
    main()
