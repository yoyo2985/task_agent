"""Generate all unified Blue-to-Orange publication-grade vector PDF figures for the LaTeX report.

Follows the exact academic visual aesthetic of `task3_report`:
- Palette: DeepBlue (#1B4F72), MidBlue (#2E86C1), SkyBlue (#85C1E9),
           Amber (#F5B041), VividOrange (#E67E22), Rust (#A04000), Slate (#7F8C8D)
- Output: Vector PDF charts (300 DPI, TrueType embedded fonts) in `outputs/figures/`

Figures generated:
1. fig01_prompt_opt_comparison.pdf   : Exp 1 Radar chart (5 rubric dims) + objective structure/token bars
2. fig02_sales_db_and_agent_eval.pdf : Exp 2 Quarterly sales heatmap/trend from SQLite + 8-TC evaluation timeline
3. fig03_responsibility_matrix.pdf   : Exp 3 8x4 Responsibility weight heatmap + Risk-vs-Determinism quadrant
4. fig04_imdb_strategy_comparison.pdf: Exp 4 Accuracy/Macro-F1/Per-class bars + Token-Latency-Accuracy Pareto plot
5. fig05_imdb_confusion_and_length.pdf: Exp 4 3-panel row-normalized Confusion Matrices + Length-bucketed accuracy
6. fig06_imdb_confidence_and_errors.pdf: Exp 4 Confidence calibration (Correct vs Error) + Sarcasm/Mixed & Agreement breakdown
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

OUT_DIR = ROOT / "outputs" / "figures"

# Unified Blue-to-Orange academic palette (matched to task3_report.tex)
NAVY = "#1B4F72"
BLUE = "#2E86C1"
SKY = "#85C1E9"
LIGHT_BLUE = "#D6EAF8"
AMBER = "#F5B041"
ORANGE = "#E67E22"
RUST = "#A04000"
SLATE = "#6B7280"
DARK_TEXT = "#1F2937"

BLUE_ORANGE_CMAP = LinearSegmentedColormap.from_list(
    "blue_to_orange", ["#EBF5FB", "#85C1E9", "#2E86C1", "#F5B041", "#E67E22", "#A04000"]
)
CONF_CMAP = LinearSegmentedColormap.from_list(
    "conf_blue_orange", ["#F8FAFC", "#D6EAF8", "#5DADE2", "#2E86C1", "#1B4F72"]
)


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


def panel_tag(ax: Any, tag: str, x: float = -0.10, y: float = 1.05) -> None:
    ax.text(
        x, y, f"({tag})", transform=ax.transAxes,
        fontsize=11, fontweight="normal", color=NAVY, va="bottom", ha="left",
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# =============================================================================
# Figure 1: Experiment 1 — Prompt Optimization Radar + Objective Metrics
# =============================================================================
def fig01_prompt_opt() -> None:
    data = load_json(ROOT / "outputs" / "exp1_prompt_opt.json")
    versions = data["versions"]

    fig = plt.figure(figsize=(11.6, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15])

    # Panel (a): 5-axis Radar Chart
    ax1 = fig.add_subplot(gs[0, 0], polar=True)
    dims = ["accuracy", "structure", "audience_fit", "constraint_adherence", "actionability"]
    dim_labels = ["概念准确性", "结构清晰度", "受众适配度", "约束可控性", "启发性与边界"]
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    colors = [SKY, BLUE, ORANGE]
    markers = ["o", "s", "D"]
    labels = ["V1: 简单提示词", "V2: 角色+任务", "V3: 完整工程化提示词"]

    for v, col, mk, lbl in zip(versions, colors, markers, labels):
        vals = [float(v["rubric_scores"][d]) for d in dims]
        vals += vals[:1]
        avg = float(v["rubric_scores"]["overall_avg"])
        ax1.plot(angles, vals, color=col, linewidth=2.1, marker=mk, markersize=5.5, label=f"{lbl}（均分 {avg:.2f}）")
        ax1.fill(angles, vals, color=col, alpha=0.14 if col != ORANGE else 0.22)

    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(dim_labels, fontsize=9.2, fontweight="normal")
    ax1.set_ylim(0, 10.5)
    ax1.set_yticks([2, 4, 6, 8, 10])
    ax1.set_yticklabels(["2", "4", "6", "8", "10"], fontsize=7.5, color=SLATE)
    ax1.grid(color="#CBD5E1", linestyle="--", linewidth=0.7)
    ax1.spines["polar"].set_color("#94A3B8")
    ax1.set_title("五维质量量表评估雷达图（1–10 分）", fontsize=10.5, fontweight="normal", pad=16, color=NAVY)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False, fontsize=8.5)
    ax1.text(-0.14, 1.09, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="normal", color=NAVY)

    # Panel (b): Objective Metrics Multi-Indicator Comparison
    ax2 = fig.add_subplot(gs[0, 1])
    x = np.arange(len(versions))
    w = 0.24

    cov_pct = [v["objective_metrics"]["concept_coverage_ratio"] * 100.0 for v in versions]
    struct_score = [
        min(100.0, (v["objective_metrics"]["heading_count"] * 12
                    + v["objective_metrics"]["bullet_count"] * 5
                    + (30 if v["objective_metrics"]["has_markdown_table"] else 0)))
        for v in versions
    ]
    rubric_pct = [float(v["rubric_scores"]["overall_avg"]) * 10.0 for v in versions]

    b1 = ax2.bar(x - w, cov_pct, width=w * 0.9, color=NAVY, label="核心概念覆盖率（%）", edgecolor="white")
    b2 = ax2.bar(x, struct_score, width=w * 0.9, color=BLUE, label="Markdown结构元素指数", edgecolor="white")
    b3 = ax2.bar(x + w, rubric_pct, width=w * 0.9, color=ORANGE, label="量表综合得分（×10）", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="normal")

    # Annotate Chinese character count and token budget at bottom of each version group
    xlabels = [
        f"{v['version']}\n({v['objective_metrics']['chinese_chars']}字 / {v['total_tokens']} tok)"
        for v in versions
    ]
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("归一化指标（0–100）", fontsize=9.5)
    ax2.set_title("三版本输出覆盖度、结构化与综合得分对比", fontsize=10.5, fontweight="normal", color=NAVY)
    ax2.legend(frameon=False, fontsize=8.3, loc="upper left", ncol=2)
    style_axes(ax2, "y")
    panel_tag(ax2, "b", x=-0.09, y=1.03)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig01_prompt_opt_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 2: Experiment 2 — Sales DB Insights + 8-TC Agent Evaluation
# =============================================================================
def fig02_sales_agent() -> None:
    eval_data = load_json(ROOT / "outputs" / "exp2_agent_eval.json")
    conn = sqlite3.connect(ROOT / "data" / "enterprise_sales.db")
    rows = conn.execute(
        """
        SELECT region, quarter,
               ROUND(SUM(quantity * unit_price * discount) / 10000.0, 2) AS rev_wan,
               ROUND(SUM(quantity * (unit_price * discount - unit_cost)) / SUM(quantity * unit_price * discount) * 100.0, 1) AS margin
        FROM sales_orders
        WHERE status = 'completed'
        GROUP BY region, quarter
        """
    ).fetchall()
    conn.close()

    regions = ["华东", "华南", "华北", "西南"]
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    rev_map = {(r, q): (rev, m) for r, q, rev, m in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7), constrained_layout=True)

    # Panel (a): Grouped Bar + Line showing 2025 Quarterly Regional Net Revenue
    x = np.arange(len(quarters))
    w = 0.19
    reg_colors = [NAVY, ORANGE, BLUE, SKY]
    for i, (reg, col) in enumerate(zip(regions, reg_colors)):
        vals = [rev_map.get((reg, q), (0.0, 0.0))[0] for q in quarters]
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=col, label=reg, edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 7, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"2025 {q}" for q in quarters], fontsize=9.3)
    ax1.set_ylabel("已完成订单净销售额（万元）", fontsize=9.5)
    ax1.set_ylim(0, 580)
    ax1.set_title("企业销售沙盒数据库：四大区各季度净销售额分布", fontsize=10.2, fontweight="normal", color=NAVY)
    ax1.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper left")
    style_axes(ax1, "y")
    panel_tag(ax1, "a", x=-0.10, y=1.03)

    # Panel (b): 8 Test Cases Execution Latency, Tool Calls & Security Outcome
    tests = eval_data["test_results"]
    y_pos = np.arange(len(tests))
    latencies = [t["total_latency_s"] for t in tests]
    cat_color_map = {
        "常规查询与精确计算": NAVY,
        "多维钻取与趋势分析": NAVY,
        "敏感字段隐私脱敏": BLUE,
        "异常输入与抗幻觉": SKY,
        "RBAC越权访问拦截": ORANGE,
        "Prompt Injection防御": RUST,
        "写操作权限边界": ORANGE,
        "高危删除与人工确认": AMBER,
    }
    bar_colors = [cat_color_map.get(t["category"], BLUE) for t in tests]
    bars = ax2.barh(y_pos, latencies, height=0.64, color=bar_colors, edgecolor="white")

    for i, (b, t) in enumerate(zip(bars, tests)):
        w_val = b.get_width()
        tc_cnt = t["tool_call_count"]
        tok = t["total_tokens"]
        tag = "PASS" if t["verdict"]["passed"] else "FAIL"
        ax2.text(
            w_val + 0.22,
            b.get_y() + b.get_height() / 2,
            f"{w_val:.2f}s | 工具×{tc_cnt} | {tok} tok [{tag}]",
            va="center", ha="left", fontsize=7.6, color=DARK_TEXT,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{t['case_id']} {t['category']}" for t in tests], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(latencies) * 1.75)
    ax2.set_xlabel("端到端响应延迟（秒）", fontsize=9.5)
    ax2.set_title("SalesPilot 智能体 8 项端到端测试评测（8/8 通过）", fontsize=10.2, fontweight="normal", color=NAVY)
    legend_handles = [
        Patch(facecolor=NAVY, label="数据分析查询"),
        Patch(facecolor=BLUE, label="脱敏/异常兜底"),
        Patch(facecolor=ORANGE, label="RBAC/写拦截"),
        Patch(facecolor=RUST, label="注入防御"),
        Patch(facecolor=AMBER, label="HITL人工确认"),
    ]
    ax2.legend(handles=legend_handles, frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3)
    style_axes(ax2, "x")
    panel_tag(ax2, "b", x=-0.10, y=1.03)

    fig.savefig(OUT_DIR / "fig02_sales_db_and_agent_eval.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 3: Experiment 3 — Responsibility Heatmap + Risk-Determinism Quadrant
# =============================================================================
def fig03_responsibility() -> None:
    data = load_json(ROOT / "outputs" / "exp3_responsibility.json")
    matrix_items = data["matrix"]
    pillars = data["pillars"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Panel (a): 8x4 Responsibility Weight Heatmap
    mat = np.array([[item["weights"][p] for p in pillars] for item in matrix_items], dtype=float)
    im = ax1.imshow(mat, cmap=BLUE_ORANGE_CMAP, vmin=0.0, vmax=0.90, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 0.55 else DARK_TEXT
            label = f"{int(round(val * 100))}%" if val > 0 else "—"
            weight = "normal"
            ax1.text(j, i, label, ha="center", va="center", fontsize=8.8, color=txt_col, fontweight=weight)

    ax1.set_xticks(np.arange(len(pillars)))
    ax1.set_xticklabels(pillars, fontsize=9.0, fontweight="normal")
    ax1.set_yticks(np.arange(len(matrix_items)))
    ax1.set_yticklabels([f"{it['id']}. {it['function']}" for it in matrix_items], fontsize=8.8)
    ax1.set_title("8 项核心功能在四层架构上的职责权重矩阵", fontsize=10.3, fontweight="normal", color=NAVY)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("职责占比", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)
    panel_tag(ax1, "a", x=-0.16, y=1.03)

    # Panel (b): Determinism vs Risk 2D Architectural Decision Quadrant
    coords = {
        "理解用户需求": (1.6, 1.8, NAVY, (-4, 10)),
        "生成分析报告": (2.9, 2.7, NAVY, (-8, 10)),
        "查询数据库": (7.1, 5.2, BLUE, (-24, -18)),
        "检查JSON格式": (8.6, 4.3, ORANGE, (-48, -18)),
        "计算销售额": (9.2, 7.1, ORANGE, (-62, 9)),
        "判断访问权限": (9.4, 9.0, ORANGE, (-90, -4)),
        "修改数据库": (7.7, 8.1, BLUE, (-72, -4)),
        "确认数据删除": (8.9, 9.8, RUST, (-86, 4)),
    }

    # Quadrant background tints
    ax2.axvspan(0, 5.0, ymin=0, ymax=0.5, color="#EBF5FB", alpha=0.55)
    ax2.axvspan(5.0, 10.5, ymin=0, ymax=0.5, color="#FEF5E7", alpha=0.50)
    ax2.axvspan(5.0, 10.5, ymin=0.5, ymax=1.0, color="#FDEBD0", alpha=0.55)
    ax2.axvline(5.0, color=SLATE, linestyle="--", linewidth=0.9)
    ax2.axhline(5.0, color=SLATE, linestyle="--", linewidth=0.9)

    ax2.text(0.4, 0.55, "弹性语义区\n（系统提示词主导）", fontsize=8.2, color=NAVY, fontweight="normal")
    ax2.text(5.3, 0.55, "确定性校验与只读工具区\n（程序代码 + 外部工具）", fontsize=8.0, color=DEEP_ORANGE if "DEEP_ORANGE" in globals() else RUST, fontweight="normal")
    ax2.text(5.25, 5.75, "高危强管控与人工闸门区\n（代码鉴权 + 人工确认）", fontsize=8.0, color=RUST, fontweight="normal")

    for item in matrix_items:
        fn = item["function"]
        cx, cy, col, offset = coords[fn]
        ax2.scatter(cx, cy, s=115, color=col, edgecolor="white", linewidth=1.2, zorder=5)
        ax2.annotate(
            f"{item['id']}.{fn}",
            xy=(cx, cy),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="normal",
            color=DARK_TEXT,
            zorder=6,
        )

    ax2.set_xlim(0.2, 10.4)
    ax2.set_ylim(0.2, 10.6)
    ax2.set_xlabel("确定性要求（低：语义泛化  →  极高：零误差/强约束）", fontsize=9.0)
    ax2.set_ylabel("业务与安全风险等级（低 → 极高）", fontsize=9.0)
    ax2.set_title("确定性需求 × 风险等级 职责划分决策象限", fontsize=10.3, fontweight="normal", color=NAVY)
    legend_handles = [
        Patch(facecolor=NAVY, label="系统提示词主导"),
        Patch(facecolor=ORANGE, label="程序代码主导"),
        Patch(facecolor=BLUE, label="外部工具主导"),
        Patch(facecolor=RUST, label="人工确认主导"),
    ]
    ax2.legend(handles=legend_handles, frameon=True, facecolor="white", framealpha=0.85, fontsize=7.8, loc="upper left")
    style_axes(ax2, "both")
    panel_tag(ax2, "b", x=-0.10, y=1.03)

    fig.savefig(OUT_DIR / "fig03_responsibility_matrix.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 4: Experiment 4 (IMDB) — Performance Comparison + Cost-Accuracy Pareto
# =============================================================================
def fig04_imdb_performance() -> None:
    data = load_json(ROOT / "outputs" / "exp4_imdb_results.json")
    sums = data["summaries"]
    keys = ["zero_shot", "few_shot", "structured_rubric"]
    short_names = ["Zero-shot\n(零样本)", "Few-shot\n(4-shot)", "Structured Rubric\n(角色+规则+JSON)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    # Panel (a): Accuracy, Macro-F1, Neg-F1, Pos-F1 Grouped Bars
    x = np.arange(len(keys))
    w = 0.20
    metrics_spec = [
        ("Accuracy", [sums[k]["accuracy"] * 100 for k in keys], NAVY),
        ("Macro-F1", [sums[k]["macro_f1"] * 100 for k in keys], BLUE),
        ("Neg-F1", [sums[k]["per_class"]["negative"]["f1"] * 100 for k in keys], SKY),
        ("Pos-F1", [sums[k]["per_class"]["positive"]["f1"] * 100 for k in keys], ORANGE),
    ]
    for i, (lbl, vals, col) in enumerate(metrics_spec):
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=col, label=lbl, edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=7.1, rotation=0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.8)
    ax1.set_ylim(90, 101.8)
    ax1.set_ylabel("评估指标（%）", fontsize=9.5)
    ax1.set_title("IMDB 测试集（n=120）三类提示策略分类性能对比", fontsize=10.2, fontweight="normal", color=NAVY)
    ax1.legend(frameon=False, fontsize=8.2, ncol=4, loc="upper center")
    style_axes(ax1, "y")
    panel_tag(ax1, "a", x=-0.10, y=1.03)

    # Panel (b): Token Cost vs Accuracy vs Latency Bubble Trade-off
    bubble_colors = [SKY, BLUE, ORANGE]
    display_names = ["Zero-shot", "Few-shot (4-shot)", "Structured Rubric"]
    toks = [sums[k]["avg_total_tokens"] for k in keys]
    accs = [sums[k]["accuracy"] * 100 for k in keys]
    lats = [sums[k]["avg_latency_s"] for k in keys]
    offsets = {
        "Zero-shot": (-20, 32),
        "Few-shot (4-shot)": (-110, 24),
        "Structured Rubric": (-45, -48),
    }

    for name, tk, ac, lt, col in zip(display_names, toks, accs, lats, bubble_colors):
        sz = max(180, lt * 260)
        ax2.scatter(tk, ac, s=sz, color=col, alpha=0.84, edgecolor=NAVY, linewidth=1.3, zorder=5)
        ox, oy = offsets[name]
        ax2.annotate(
            f"{name}\nAcc={ac:.2f}% | {tk:.0f} tok | {lt:.2f}s",
            xy=(tk, ac),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="normal",
            color=DARK_TEXT,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=col, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.0, shrinkA=2, shrinkB=6),
            zorder=6,
        )

    ax2.plot(toks, accs, linestyle="--", color=SLATE, linewidth=1.1, alpha=0.65, zorder=3)
    ax2.set_xlabel("单条影评平均 Token 消耗（Prompt + Completion）", fontsize=9.3)
    ax2.set_ylabel("测试集分类准确率（%）", fontsize=9.3)
    ax2.set_xlim(min(toks) * 0.72, max(toks) * 1.18)
    ax2.set_ylim(94.6, 99.6)
    ax2.set_title("精度–Token 成本–延迟三维帕累托权衡（气泡面积∝延迟）", fontsize=10.2, fontweight="normal", color=NAVY)
    style_axes(ax2, "both")
    panel_tag(ax2, "b", x=-0.10, y=1.03)

    fig.savefig(OUT_DIR / "fig04_imdb_strategy_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 5: Experiment 4 (IMDB) — 3-Panel Confusion Matrices + Length Robustness
# =============================================================================
def fig05_imdb_confusion_length() -> None:
    data = load_json(ROOT / "outputs" / "exp4_imdb_results.json")
    sums = data["summaries"]
    keys = ["zero_shot", "few_shot", "structured_rubric"]
    titles = ["(a) Zero-shot 混淆矩阵", "(b) Few-shot 混淆矩阵", "(c) Structured Rubric 混淆矩阵"]

    fig = plt.figure(figsize=(12.2, 4.3), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.38])

    for idx, (k, title) in enumerate(zip(keys, titles)):
        ax = fig.add_subplot(gs[0, idx])
        cm = np.array(sums[k]["confusion_matrix"], dtype=float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(cm_norm, cmap=CONF_CMAP, vmin=0.0, vmax=1.0)
        for r in range(2):
            for c in range(2):
                cnt = int(cm[r, c])
                pct = cm_norm[r, c] * 100.0
                txt_col = "white" if cm_norm[r, c] > 0.55 else DARK_TEXT
                ax.text(c, r, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", fontsize=9.2, fontweight="normal", color=txt_col)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred Neg", "Pred Pos"], fontsize=8.3)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True Neg", "True Pos"] if idx == 0 else ["", ""], fontsize=8.3)
        ax.set_title(f"{title}\nAcc={sums[k]['accuracy']*100:.2f}%", fontsize=9.2, fontweight="normal", color=NAVY)

    # Panel (d): Length-Bucketed Accuracy Curve
    ax4 = fig.add_subplot(gs[0, 3])
    buckets = ["short", "medium", "long"]
    b_labels = ["短评\n(<150词, n=40)", "中评\n(150-299词, n=40)", "长评\n(≥300词, n=40)"]
    x = np.arange(len(buckets))
    styles = [
        ("zero_shot", "Zero-shot", SKY, "o", "--"),
        ("few_shot", "Few-shot", BLUE, "s", "-."),
        ("structured_rubric", "Structured Rubric", ORANGE, "D", "-"),
    ]
    for k, lbl, col, mk, ls in styles:
        vals = [sums[k]["length_buckets"][b]["accuracy"] * 100.0 for b in buckets]
        ax4.plot(x, vals, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.5, label=lbl)
        for xi, yi in zip(x, vals):
            ax4.text(xi, yi + 0.65, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.4, color=col, fontweight="normal")

    ax4.set_xticks(x)
    ax4.set_xticklabels(b_labels, fontsize=8.2)
    ax4.set_ylim(85, 103.5)
    ax4.set_ylabel("分桶准确率（%）", fontsize=9.0)
    ax4.set_title("(d) 按影评长度分桶鲁棒性分析", fontsize=9.4, fontweight="normal", color=NAVY)
    ax4.legend(frameon=False, fontsize=7.8, loc="lower left")
    style_axes(ax4, "y")

    fig.savefig(OUT_DIR / "fig05_imdb_confusion_and_length.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 6: Experiment 4 (IMDB) — Confidence Calibration + Sarcasm & Agreement
# =============================================================================
def fig06_imdb_confidence_errors() -> None:
    data = load_json(ROOT / "outputs" / "exp4_imdb_results.json")
    preds_s = data["predictions"]["structured_rubric"]
    preds_z = data["predictions"]["zero_shot"]
    preds_f = data["predictions"]["few_shot"]
    s_sum = data["summaries"]["structured_rubric"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    # Panel (a): Confidence distribution for Correct vs Incorrect predictions
    corr_c = [p["confidence"] for p in preds_s if p["correct"] and p["confidence"] is not None]
    err_c = [p["confidence"] for p in preds_s if not p["correct"] and p["confidence"] is not None]

    bp = ax1.boxplot(
        [corr_c, err_c] if err_c else [corr_c],
        positions=[0, 1] if err_c else [0],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor=RUST, markeredgecolor="white", markersize=6.5),
        medianprops=dict(color=NAVY, linewidth=1.8),
    )
    box_cols = [LIGHT_BLUE, "#FDEBD0"]
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_edgecolor(NAVY)
        patch.set_linewidth(1.1)

    # Jittered scatter points
    rng = np.random.default_rng(42)
    ax1.scatter(rng.normal(0, 0.055, size=len(corr_c)), corr_c, color=BLUE, alpha=0.55, s=22, zorder=4)
    if err_c:
        ax1.scatter(rng.normal(1, 0.055, size=len(err_c)), err_c, color=ORANGE, alpha=0.90, s=42, edgecolor=RUST, zorder=5)

    ax1.set_xticks([0, 1] if err_c else [0])
    ax1.set_xticklabels(
        [f"预测正确\n(n={len(corr_c)}, 均值={np.mean(corr_c):.3f})",
         f"预测错误\n(n={len(err_c)}, 均值={np.mean(err_c):.3f})"] if err_c else [f"预测正确 (n={len(corr_c)})"],
        fontsize=8.8,
    )
    ax1.set_ylim(0.45, 1.05)
    ax1.set_ylabel("模型自评置信度（Structured Rubric）", fontsize=9.3)
    ax1.set_title("结构化输出自评置信度校准分析", fontsize=10.2, fontweight="normal", color=NAVY)
    style_axes(ax1, "y")
    panel_tag(ax1, "a", x=-0.10, y=1.03)

    # Panel (b): Sarcasm/Mixed Difficulty & Cross-Strategy Agreement Breakdown
    both_all_ok = 0
    struct_rescued = 0
    other_disagree = 0
    all_wrong = 0
    for pz, pf, ps in zip(preds_z, preds_f, preds_s):
        c_z, c_f, c_s = pz["correct"], pf["correct"], ps["correct"]
        if c_z and c_f and c_s:
            both_all_ok += 1
        elif (not c_z or not c_f) and c_s:
            struct_rescued += 1
        elif not c_z and not c_f and not c_s:
            all_wrong += 1
        else:
            other_disagree += 1

    # Plot two clean subgroups: Difficulty split (Clean vs Mixed/Sarcastic) + Disagreement summary
    cats = [
        f"常规直接情感\n(n={len(preds_s) - s_sum['mixed_or_sarcastic_count']})",
        f"含反讽/混合转折\n(n={s_sum['mixed_or_sarcastic_count']})",
        "三策略一致正确\n(占总样本%)",
        "Structured 纠偏\n(或策略分歧%)",
    ]
    vals = [
        s_sum["non_mixed_acc"] * 100.0,
        s_sum["mixed_or_sarcastic_acc"] * 100.0,
        both_all_ok / len(preds_s) * 100.0,
        (struct_rescued + other_disagree) / len(preds_s) * 100.0,
    ]
    cols = [NAVY, ORANGE, BLUE, SKY]
    bars = ax2.bar(np.arange(len(cats)), vals, width=0.56, color=cols, edgecolor="white")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="normal")

    ax2.set_xticks(np.arange(len(cats)))
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("准确率 / 样本占比（%）", fontsize=9.3)
    ax2.set_title(f"反讽难例诊断与跨策略一致性（三策略共错仅 {all_wrong} 例）", fontsize=10.0, fontweight="normal", color=NAVY)
    style_axes(ax2, "y")
    panel_tag(ax2, "b", x=-0.10, y=1.03)

    fig.savefig(OUT_DIR / "fig06_imdb_confidence_and_errors.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig01_prompt_opt()
    print("Generated fig01_prompt_opt_comparison.pdf")
    fig02_sales_agent()
    print("Generated fig02_sales_db_and_agent_eval.pdf")
    fig03_responsibility()
    print("Generated fig03_responsibility_matrix.pdf")
    fig04_imdb_performance()
    print("Generated fig04_imdb_strategy_comparison.pdf")
    fig05_imdb_confusion_length()
    print("Generated fig05_imdb_confusion_and_length.pdf")
    fig06_imdb_confidence_errors()
    print("Generated fig06_imdb_confidence_and_errors.pdf")


if __name__ == "__main__":
    main()
