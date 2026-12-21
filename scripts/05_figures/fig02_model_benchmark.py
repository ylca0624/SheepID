#!/usr/bin/env python3
"""Build SheepID final Fig. 2 (Fig2_model_benchmark.png / .pdf):
  A: Accuracy (0.6-1.0) across 5 models x 6 high-contrast methods x 5 log-spaced densities
  B: Macro-F1 (0.5-1.0) across 5 models x 6 high-contrast methods x 5 log-spaced densities
     - Only leftmost column (L2 logistic) shows y-axis numbers; faint horizontal gridlines across all 5
     - Solid black circle = Primary model (50K OvR-AFContrast + L2 logistic)
     - Dashed black circle = Comparison model (10K OvR-AFContrast + MLP)
  C: L2 logistic 5-fold macro-F1 stability at 1K, 10K, and 50K SNPs
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

import common as U

MODEL_ORDER = ["Logistic_L2", "MLP_Shallow", "LightGBM", "XGBoost", "ExtraTrees"]
MODEL_LABELS = {
    "Logistic_L2": "L2 logistic",
    "MLP_Shallow": "MLP",
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
    "ExtraTrees": "ExtraTrees",
}
PANEL_SIZES = [1000, 5000, 10000, 20000, 50000]
PANEL_LABELS = {1000: "1K", 5000: "5K", 10000: "10K", 20000: "20K", 50000: "50K"}

METHOD_ORDER_AB = ["Random", "Global_WC_FST", "PCA_weight", "Informativeness", "MI", "OvR_AFContrast"]
METHOD_ORDER_C = ["OvR_AFContrast", "Informativeness", "MI", "Random", "PCA_weight", "Global_WC_FST"]

# 6 maximally separated discrete colors (Crimson vs Teal-Green for OvR vs MI; Cobalt vs Amber for Info vs PCA)
METHOD_STYLE = {
    "OvR_AFContrast":  {"label": "OvR-AFContrast",           "color": "#D53022", "marker": "X", "ls": "-"},
    "Informativeness": {"label": "Informativeness",          "color": "#2B6CB0", "marker": "D", "ls": "--"},
    "MI":              {"label": "Mutual information",       "color": "#1B9E77", "marker": "P", "ls": "-."},
    "Random":          {"label": "Random",                   "color": "#5C6773", "marker": "o", "ls": "-"},
    "PCA_weight":      {"label": "PCA weight",               "color": "#E68A00", "marker": "^", "ls": "--"},
    "Global_WC_FST":   {"label": r"Global $F_{\mathrm{ST}}$","color": "#7B4BB7", "marker": "s", "ls": ":"},
}

PANEL_C_SPECS = [
    (1000,  "1K SNPs",  (0.55, 0.86), [0.55, 0.65, 0.75, 0.85]),
    (10000, "10K SNPs", (0.72, 0.93), [0.75, 0.80, 0.85, 0.90]),
    (50000, "50K SNPs", (0.78, 0.95), [0.80, 0.85, 0.90, 0.95]),
]


def load_fig2_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    d150 = pd.read_csv(U.IN_DIR / "bench_150.tsv", sep="\t")
    d750 = pd.read_csv(U.IN_DIR / "bench_750.tsv", sep="\t")
    assert len(d150) == 150 and len(d750) == 750
    return d150, d750


def plot_ab_row(
    axes_row: list[plt.Axes],
    d150: pd.DataFrame,
    field: str,
    ylabel: str,
    y_lo: float,
    show_titles: bool,
    show_xlabels: bool,
) -> None:
    for col, model in enumerate(MODEL_ORDER):
        ax = axes_row[col]
        for method in METHOD_ORDER_AB:
            st = METHOD_STYLE[method]
            s = d150[(d150["model"] == model) & (d150["method"] == method)].sort_values("panel_size")
            ax.plot(
                s["panel_size"], s[field],
                color=st["color"], marker=st["marker"], ls=st["ls"],
                markersize=2.8, lw=1.05 if method == "OvR_AFContrast" else 0.92,
                zorder=5 if method == "OvR_AFContrast" else 3,
            )

        ax.set_xscale("log", base=10)
        ax.set_xticks(PANEL_SIZES)
        ax.set_xticklabels([PANEL_LABELS[n] for n in PANEL_SIZES], fontsize=6.2)
        ax.minorticks_off()
        ax.set_xlim(760, 68000)
        ax.set_ylim(y_lo, 1.012)
        ticks = np.round(np.arange(y_lo, 1.001, 0.1), 1)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.grid(axis="y", color="#EAEAEA", lw=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=2.4, pad=1.8, width=0.55)
        ax.tick_params(axis="y", labelsize=6.5, length=2.4 if col == 0 else 0.0, pad=2.0, width=0.55)

        if not show_xlabels:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.tick_params(axis="x", labelrotation=40, pad=1.5)

        if col == 0:
            ax.set_ylabel(ylabel, fontsize=7.6, labelpad=3.5)
            # Solid black circle: Primary model (50K OvR-AFContrast + L2 logistic)
            v50 = float(d150[(d150["model"] == "Logistic_L2") & (d150["method"] == "OvR_AFContrast") & (d150["panel_size"] == 50000)][field].iloc[0])
            ax.scatter([50000], [v50], s=58, facecolors="none", edgecolors="#111111", linewidths=1.1, linestyles="-", zorder=7)
        else:
            ax.tick_params(axis="y", labelleft=False)
            if col == 1:
                # Dashed black circle: Comparison model (10K OvR-AFContrast + MLP)
                final = float(d150[(d150["model"] == "MLP_Shallow") & (d150["method"] == "OvR_AFContrast") & (d150["panel_size"] == 10000)][field].iloc[0])
                ax.scatter([10000], [final], s=66, facecolors="none", edgecolors="#111111", linewidths=1.1, linestyles="--", zorder=7)

        if show_titles:
            ax.set_title(MODEL_LABELS[model], fontsize=7.8, fontweight="bold", pad=5.5)


def plot_panel_c(axes_c: list[plt.Axes], d750: pd.DataFrame) -> None:
    sub = d750[d750["model"] == "Logistic_L2"]
    fold_offsets = {1: -0.15, 2: -0.075, 3: 0.0, 4: 0.075, 5: 0.15}

    for col, (ps, title, xlim, xticks) in enumerate(PANEL_C_SPECS):
        ax = axes_c[col]
        ax.axhspan(-0.44, 0.44, facecolor="#FDECEA", edgecolor="none", zorder=0)
        for y in range(6):
            ax.axhline(y, color="#F2F2F2", lw=0.45, zorder=0.5)

        s_ps = sub[sub["panel_size"] == ps]
        for y, method in enumerate(METHOD_ORDER_C):
            st = METHOD_STYLE[method]
            m_df = s_ps[s_ps["method"] == method].sort_values("fold")
            vals = m_df["macro_f1"].to_numpy(dtype=float)
            folds = m_df["fold"].to_numpy(dtype=int)
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1))

            y_pts = [y + fold_offsets[int(f)] for f in folds]
            ax.scatter(vals, y_pts, s=14, facecolors="white", edgecolors=st["color"], linewidths=0.75, alpha=0.92, zorder=3)
            ax.errorbar(
                mean_v, y, xerr=sd_v, fmt=st["marker"], color=st["color"], ecolor=st["color"],
                elinewidth=1.15, capsize=2.2, capthick=0.85, markersize=4.6,
                markerfacecolor=st["color"], markeredgecolor="white", markeredgewidth=0.3, zorder=5,
            )
            if ps == 50000 and method == "OvR_AFContrast":
                ax.scatter([mean_v], [y], s=78, facecolors="none", edgecolors="#111111", linewidths=1.05, zorder=7)

        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_ylim(5.55, -0.55)
        ax.set_yticks(range(6))
        if col == 0:
            ax.set_yticklabels([METHOD_STYLE[m]["label"] for m in METHOD_ORDER_C], fontsize=6.9)
            ax.tick_params(axis="y", length=0, pad=4.0)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#EAEAEA", lw=0.45, zorder=0.2)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=6.4, length=2.4, pad=2.0, width=0.55)
        ax.set_title(title, fontsize=7.8, fontweight="bold", pad=5.0)


def main() -> None:
    U.setup_rcparams()
    d150, d750 = load_fig2_data()

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 174.0 * U.MM_TO_IN))

    # Top rows A & B (5 columns)
    gs_ab = fig.add_gridspec(2, 5, left=0.088, right=0.985, top=0.945, bottom=0.495, wspace=0.14, hspace=0.14)
    axes_a = [fig.add_subplot(gs_ab[0, c]) for c in range(5)]
    axes_b = [fig.add_subplot(gs_ab[1, c]) for c in range(5)]

    plot_ab_row(axes_a, d150, "accuracy_stage_a", "Accuracy", 0.6, show_titles=True, show_xlabels=False)
    plot_ab_row(axes_b, d150, "macro_f1_stage_a", "Macro-F1", 0.5, show_titles=False, show_xlabels=True)

    # Shared x-axis label under Panel B
    fig.text(0.536, 0.440, "SNP panel size", ha="center", va="center", fontsize=7.6)

    # Two-tier centered legend between Panel B and Panel C
    meth_handles = [
        Line2D(
            [0], [0], color=METHOD_STYLE[m]["color"], marker=METHOD_STYLE[m]["marker"],
            ls=METHOD_STYLE[m]["ls"], markersize=4.0, lw=1.1, label=METHOD_STYLE[m]["label"],
        )
        for m in METHOD_ORDER_AB
    ]
    fig.legend(
        handles=meth_handles, loc="upper center", bbox_to_anchor=(0.535, 0.422),
        ncol=6, frameon=False, fontsize=6.2, handlelength=1.6, handletextpad=0.35, columnspacing=0.95,
    )

    # Custom highlight handles (solid circle & dashed circle) drawn cleanly via legend
    hl_handles = [
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor="#111111", markeredgewidth=1.1, markersize=6.8,
               label="Primary model (50K OvR-AFContrast + L2 logistic)"),
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor="#111111", markeredgewidth=1.1, markersize=6.8,
               label="Comparison model (10K OvR-AFContrast + MLP)"),
    ]
    leg2 = fig.legend(
        handles=hl_handles, loc="upper center", bbox_to_anchor=(0.535, 0.391),
        ncol=2, frameon=False, fontsize=6.3, handletextpad=0.45, columnspacing=1.6,
    )
    # Render second highlight ring with dashed outline in the legend
    # (Matplotlib Line2D marker edge is always solid, so replace handle 2 with dashed scatter proxy!)
    leg2.remove()
    h_solid = axes_a[0].scatter([], [], s=48, facecolors="none", edgecolors="#111111", linewidths=1.05, linestyles="-",
                                label="Primary model (50K OvR-AFContrast + L2 logistic)")
    h_dash = axes_a[0].scatter([], [], s=52, facecolors="none", edgecolors="#111111", linewidths=1.05, linestyles="--",
                               label="Comparison model (10K OvR-AFContrast + MLP)")
    fig.legend(
        handles=[h_solid, h_dash], loc="upper center", bbox_to_anchor=(0.535, 0.391),
        ncol=2, frameon=False, fontsize=6.3, handletextpad=0.35, columnspacing=1.5, scatterpoints=1,
    )

    # Bottom row C (3 columns for L2 logistic 5-fold stability)
    gs_c = fig.add_gridspec(1, 3, left=0.165, right=0.985, top=0.320, bottom=0.068, wspace=0.14)
    axes_c = [fig.add_subplot(gs_c[0, c]) for c in range(3)]
    plot_panel_c(axes_c, d750)
    fig.text(0.575, 0.022, "L2 logistic per-fold macro-F1 (mean \u00b1 SD)", ha="center", va="center", fontsize=7.6)

    U.add_panel_label(fig, axes_a[0], "A", dx=-0.072, dy=0.014, fontsize=10.5)
    U.add_panel_label(fig, axes_b[0], "B", dx=-0.072, dy=0.004, fontsize=10.5)
    U.add_panel_label(fig, axes_c[0], "C", dx=-0.148, dy=0.016, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. 2 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. 2 text outside canvas: {outside}"

    U.save_figure(fig, "Fig2_model_benchmark", dpi=600)
    plt.close(fig)
    print("Fig. 2 final complete!")


if __name__ == "__main__":
    main()
