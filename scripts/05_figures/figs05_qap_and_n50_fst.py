#!/usr/bin/env python3
"""Build SheepID final Fig. S5 (FigS5_misidentification_ROC_and_N50_FST.png / .pdf):
  A: Left = ROC curves predicting misidentified breed pairs from low pairwise Hudson F_ST
            (50K L2 logistic AUROC = 0.9195; 10K MLP AUROC = 0.9027)
     Right = 100,000-permutation QAP null distribution of AUROC (P = 1.0e-5)
  B: 44-breed N_50 versus nearest-breed Hudson F_ST scatter and log-linear trend
     grouped by breeding system (Spearman rho = -0.6234; partial rho = -0.6016, P = 1.57e-5)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

import common as U


def draw_panel_a(ax_roc: plt.Axes, ax_qap: plt.Axes) -> None:
    pairs = pd.read_csv(U.IN_DIR / "fst_946_confusion.tsv", sep="\t")
    qap_sum = pd.read_csv(U.IN_DIR / "qap_summary.tsv", sep="\t").set_index("model")
    qap_perm = pd.read_csv(U.IN_DIR / "qap_100k_perm.tsv.gz", sep="\t")

    score = -pairs["Hudson_FST"].to_numpy(dtype=float)
    y_lr = (pairs["50K_mutual_errors"].to_numpy(dtype=int) > 0).astype(int)
    y_mlp = (pairs["10K_mutual_errors"].to_numpy(dtype=int) > 0).astype(int)

    fpr_lr, tpr_lr, _ = roc_curve(y_lr, score)
    fpr_mlp, tpr_mlp, _ = roc_curve(y_mlp, score)
    auc_lr = float(roc_auc_score(y_lr, score))
    auc_mlp = float(roc_auc_score(y_mlp, score))

    assert abs(auc_lr - float(qap_sum.loc["50K_Logistic", "auc"])) < 1e-4
    assert abs(auc_mlp - float(qap_sum.loc["10K_MLP", "auc"])) < 1e-4

    # --- A left: ROC curves ---
    ax_roc.set_axisbelow(True)
    ax_roc.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", ls=":", lw=0.9, label="Chance (AUROC = 0.5000)", zorder=1)
    ax_roc.plot(fpr_lr, tpr_lr, color=U.RED, ls="-", lw=1.45,
                label=f"50K L2 logistic (AUROC = {auc_lr:.4f})", zorder=4)
    ax_roc.plot(fpr_mlp, tpr_mlp, color=U.BLUE, ls="--", lw=1.35,
                label=f"10K MLP (AUROC = {auc_mlp:.4f})", zorder=3)

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.03)
    ax_roc.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_roc.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_roc.tick_params(labelsize=6.3)
    ax_roc.set_xlabel("False positive rate (non-confused pairs)", fontsize=6.8, labelpad=2.2)
    ax_roc.set_ylabel("True positive rate (confused pairs)", fontsize=6.8, labelpad=2.2)
    ax_roc.set_title(r"Predicting confused pairs from low Hudson $F_{\mathrm{ST}}$", fontsize=7.0, fontweight="bold", loc="left", pad=4.0)
    ax_roc.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD",
                  fontsize=5.6, handlelength=1.6, handletextpad=0.4, borderpad=0.3)

    # --- A right: 100,000-permutation QAP null distribution ---
    null_auc = qap_perm["auc"].to_numpy(dtype=float)
    assert len(null_auc) == 100000
    assert int((null_auc >= auc_lr).sum()) == 0
    assert int((null_auc >= auc_mlp).sum()) == 0

    ax_qap.set_axisbelow(True)
    ax_qap.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax_qap.hist(null_auc, bins=48, color="#B8CCE4", edgecolor="#7698CA", lw=0.35, alpha=0.88, zorder=2,
                label="QAP null (100,000 permutations)")
    ax_qap.axvline(auc_lr, color=U.RED, ls="-", lw=1.35, zorder=5)
    ax_qap.axvline(auc_mlp, color=U.BLUE, ls="--", lw=1.25, zorder=5)

    ymax = ax_qap.get_ylim()[1]
    ax_qap.set_ylim(0, ymax * 1.18)
    ax_qap.set_xlim(0.20, 1.00)
    ax_qap.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_qap.tick_params(labelsize=6.3)
    ax_qap.set_xlabel("Permuted / observed AUROC", fontsize=6.8, labelpad=2.2)
    ax_qap.set_ylabel("Permutation count", fontsize=6.8, labelpad=2.2)
    ax_qap.set_title("QAP permutation test (100,000 permutations)", fontsize=7.0, fontweight="bold", loc="left", pad=4.0)

    ax_qap.annotate(
        f"50K LR: {auc_lr:.4f}\n10K MLP: {auc_mlp:.4f}\n" + r"Both $P = 1.0 \times 10^{-5}$",
        xy=(auc_mlp, ymax * 0.72), xytext=(0.66, ymax * 0.88),
        ha="left", va="top", fontsize=5.55, fontweight="bold", color="#222222",
        arrowprops=dict(arrowstyle="->", color=U.RED, lw=0.75, shrinkA=2.0, shrinkB=2.0),
        bbox=dict(facecolor="white", edgecolor="#CCCCCC", lw=0.45, boxstyle="round,pad=0.25", alpha=0.95),
        zorder=7,
    )
    ax_qap.text(0.50, ymax * 1.04, f"Null max = {null_auc.max():.4f}",
                ha="center", va="bottom", fontsize=5.35, color="#4A6482")


def draw_panel_b(ax: plt.Axes) -> None:
    df = pd.read_csv(U.TBL_DIR / "Table_S2.tsv", sep="\t")
    df["N50_k"] = df["N50"].astype(float) / 1000.0
    fst = df["Nearest_FST"].to_numpy(dtype=float)
    n50_k = df["N50_k"].to_numpy(dtype=float)
    rho, _ = spearmanr(fst, df["N50"].to_numpy(dtype=float))
    assert abs(rho - (-0.6234)) < 0.001, f"Unexpected Spearman rho: {rho}"

    sys_order = ["Specialized_commercial", "Chinese_cultivated", "Local"]
    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)

    for sys_key in sys_order:
        sub = df[df["Breeding_system"] == sys_key]
        sz = 20.0 + 18.0 * np.sqrt(sub["FROH_total"].to_numpy(dtype=float) * 100.0)
        ax.scatter(
            sub["Nearest_FST"], sub["N50_k"], s=sz,
            color=U.SYSTEM_COLORS[sys_key], marker=U.SYSTEM_MARKERS[sys_key],
            edgecolors="white", linewidths=0.45, alpha=0.90, zorder=4,
            label=f"{U.SYSTEM_LABELS[sys_key]} (n = {len(sub)})",
        )

    lx = np.log10(fst)
    slope, intercept = np.polyfit(lx, n50_k, 1)
    xs_fit = np.geomspace(fst.min() * 0.85, fst.max() * 1.12, 120)
    ax.plot(xs_fit, slope * np.log10(xs_fit) + intercept, color="#444444", ls="--", lw=1.0, zorder=3)

    # Highlight key contrasting breeds clearly without touching the regression line
    bmap = df.set_index("Code")
    label_specs = {
        "OUL": ( 0.14,  0.26, "left"),
        "MON": (-0.18, -0.78, "right"),
        "SUT": (-0.14,  0.34, "right"),
        "WRK": ( 0.14, -0.32, "left"),
        "DMA": ( 0.14,  0.22, "left"),
        "TIM": (-0.15, -0.34, "right"),
        "HUS": ( 0.14,  0.24, "left"),
        "TAN": ( 0.14, -0.26, "left"),
        "SAM": (-0.08,  0.38, "right"),
        "EFR": ( 0.18, -0.02, "left"),
        "DME": ( 0.18,  0.46, "left"),
        "CHA": (-0.16, -0.10, "right"),
        "CBL": (-0.14,  0.22, "right"),
    }
    for code, (dlx, dy, ha) in label_specs.items():
        if code not in bmap.index:
            continue
        xv = float(bmap.loc[code, "Nearest_FST"])
        yv = float(bmap.loc[code, "N50_k"])
        ax.annotate(
            code, xy=(xv, yv), xytext=(xv * (10.0 ** dlx), yv + dy),
            ha=ha, va="center", fontsize=5.55, fontweight="bold", color="#222222",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.45, shrinkA=1.0, shrinkB=2.2),
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.0018, 0.24)
    ax.set_ylim(0.0, 5.15)
    ax.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_xticklabels(["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2"], fontsize=6.2)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.tick_params(axis="y", labelsize=6.3)
    ax.set_xlabel(r"Nearest-breed pairwise Hudson $F_{\mathrm{ST}}$ (log scale)", fontsize=6.8, labelpad=2.2)
    ax.set_ylabel(r"$N_{50}$ (thousand SNPs)", fontsize=6.8, labelpad=2.2)
    ax.set_title(r"Breed-level marker concentration ($N_{50}$) versus nearest-breed genetic differentiation across 44 breeds",
                 fontsize=7.0, fontweight="bold", loc="left", pad=4.0)

    stat_txt = (
        r"Spearman $\rho = -0.6234$" + "\n"
        r"Partial $\rho = -0.6016$, $P = 1.57 \times 10^{-5}$"
    )
    ax.text(
        0.02, 0.12, stat_txt, transform=ax.transAxes, ha="left", va="bottom",
        fontsize=5.85, color="#222222",
        bbox=dict(facecolor="white", edgecolor="#CCCCCC", lw=0.45, boxstyle="round,pad=0.28", alpha=0.95),
        zorder=7,
    )

    leg_handles = [
        Line2D([0], [0], marker=U.SYSTEM_MARKERS[k], ls="none",
               color=U.SYSTEM_COLORS[k], markerfacecolor=U.SYSTEM_COLORS[k],
               markeredgecolor="white", markeredgewidth=0.45, markersize=5.2,
               label=f"{U.SYSTEM_LABELS[k]} ({len(df[df['Breeding_system'] == k])})")
        for k in sys_order
    ]
    ax.legend(handles=leg_handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD",
              fontsize=5.7, handletextpad=0.35, borderpad=0.3)


def main() -> None:
    U.setup_rcparams()
    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 152.0 * U.MM_TO_IN))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.96, 1.12], left=0.095, right=0.975, top=0.945, bottom=0.072, hspace=0.34)
    gs_a = gs[0].subgridspec(1, 2, wspace=0.25)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])
    ax_b = fig.add_subplot(gs[1])

    draw_panel_a(ax_a1, ax_a2)
    draw_panel_b(ax_b)

    U.add_panel_label(fig, ax_a1, "A", dx=-0.072, dy=0.015, fontsize=10.5)
    U.add_panel_label(fig, ax_b,  "B", dx=-0.072, dy=0.015, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. S5 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S5 text outside canvas: {outside}"

    U.save_figure(fig, "FigS5_misidentification_ROC_and_N50_FST", dpi=600)
    plt.close(fig)
    print("Fig. S5 final complete!")


if __name__ == "__main__":
    main()
