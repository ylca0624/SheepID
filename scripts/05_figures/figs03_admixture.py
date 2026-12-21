#!/usr/bin/env python3
"""Build SheepID final Fig. S3 (FigS3_ADMIXTURE.png / .pdf):
  A: 5-fold cross-validation error across K = 2-12 (highlighting minimum K = 8, 0.4492)
  B: Stacked ancestry proportions exclusively for K = 2, 3, 4, and 8 (1,289 sheep),
     with unified saturated G1-G12 top group strip (no redundant C1-C8 legend) and wide
     canvas preventing small-breed code and G12 crowding.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

import common as U

# 8 distinct saturated ADMIXTURE ancestry component colors (C1..C8)
ADMIX_COMP_COLORS = {
    "C1": "#D53022",
    "C2": "#2E6FD8",
    "C3": "#2E8B57",
    "C4": "#E68A00",
    "C5": "#7E3AA8",
    "C6": "#008B8B",
    "C7": "#D84A88",
    "C8": "#8B5A2B",
}


def main() -> None:
    U.setup_rcparams()
    cv = pd.read_csv(U.IN_DIR / "admix_cv.tsv", sep="\t").sort_values("K").reset_index(drop=True)
    ord_df = pd.read_csv(U.IN_DIR / "admix_order.tsv", sep="\t")
    q_long = pd.read_csv(U.IN_DIR / "admix_q_long.tsv.gz", sep="\t")
    s1 = pd.read_csv(U.TBL_DIR / "Table_S1.tsv", sep="\t")

    iid2code = dict(zip(s1["IID"], s1["Code"]))
    iid2gid = dict(zip(s1["IID"], s1["Group"].str.replace("G", "", regex=False).astype(int)))

    # Order individuals strictly by G1-G12 -> Breed_code -> original plot_order (matching Fig. 4B / Table S1)
    ord_df["Code"] = ord_df["IID"].map(iid2code)
    ord_df["Group_id"] = ord_df["IID"].map(iid2gid).astype(int)
    ord_df = ord_df.sort_values(["Group_id", "Code", "plot_order"]).reset_index(drop=True)
    iids = list(ord_df["IID"])
    codes = list(ord_df["Code"])
    gids = ord_df["Group_id"].to_numpy(dtype=int)
    n_ind = len(iids)
    assert n_ind == 1289

    # Wide canvas: 214 mm x 162 mm so small breeds (SAM, DOR, EFR, WAG, TUV) & G12 never crowd
    fig = plt.figure(figsize=(214.0 * U.MM_TO_IN, 162.0 * U.MM_TO_IN))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[0.78, 2.20],
                                left=0.068, right=0.988, top=0.952, bottom=0.145, hspace=0.28)

    # --- Panel A: CV error K = 2-12 ---
    ax_a = fig.add_subplot(gs_outer[0])
    ax_a.set_axisbelow(True)
    ax_a.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ks = cv["K"].to_numpy(dtype=int)
    errs = cv["cv_error"].to_numpy(dtype=float)
    ax_a.plot(ks, errs, color=U.BLUE, lw=1.35, marker="o", markersize=4.2, markerfacecolor="white", markeredgewidth=1.1, zorder=3)
    k_min_idx = int(np.argmin(errs))
    k_min, e_min = int(ks[k_min_idx]), float(errs[k_min_idx])
    assert k_min == 8 and abs(e_min - 0.44916) < 1e-5
    ax_a.scatter([k_min], [e_min], s=48, color=U.RED, edgecolors="#111111", linewidths=0.7, zorder=5)
    ax_a.annotate(f"Minimum: K = {k_min} ({e_min:.4f})", xy=(k_min, e_min), xytext=(k_min + 0.55, e_min + 0.0045),
                  ha="left", va="bottom", fontsize=6.6, fontweight="bold", color=U.RED,
                  arrowprops=dict(arrowstyle="->", color=U.RED, lw=0.8, shrinkA=1.5, shrinkB=3.5),
                  bbox=dict(facecolor="white", edgecolor="#F1C0BC", lw=0.45, pad=1.2, alpha=0.94), zorder=6)
    ax_a.set_xlim(1.5, 12.5)
    ax_a.set_xticks(ks)
    ax_a.set_ylim(0.4470, 0.4685)
    ax_a.tick_params(labelsize=6.6)
    ax_a.set_xlabel(r"Number of ancestry clusters ($K$)", fontsize=7.4, labelpad=2.0)
    ax_a.set_ylabel("5-fold CV error", fontsize=7.4, labelpad=3.0)

    # --- Panel B: Group strip + K = 2, 3, 4, 8 stacked bars ---
    ks_show = [2, 3, 4, 8]
    gs_b = gs_outer[1].subgridspec(5, 1, height_ratios=[0.28, 1.0, 1.0, 1.0, 1.0], hspace=0.16)
    ax_grp = fig.add_subplot(gs_b[0])
    axes_k = [fig.add_subplot(gs_b[i + 1]) for i in range(4)]

    # Compute breed boundaries and group boundaries
    breed_spans = []
    i = 0
    while i < n_ind:
        j = i + 1
        while j < n_ind and codes[j] == codes[i]:
            j += 1
        breed_spans.append((codes[i], i, j))
        i = j

    grp_spans = []
    i = 0
    while i < n_ind:
        j = i + 1
        while j < n_ind and gids[j] == gids[i]:
            j += 1
        grp_spans.append((int(gids[i]), i, j))
        i = j

    # Top G1-G12 unified color strip
    ax_grp.set_xlim(0, n_ind)
    ax_grp.set_ylim(0, 1)
    ax_grp.axis("off")
    for g, s0, s1_idx in grp_spans:
        ax_grp.add_patch(Rectangle((s0, 0.0), s1_idx - s0, 1.0, facecolor=U.GROUP_COLORS[g], edgecolor="white", lw=0.6))
        mid = 0.5 * (s0 + s1_idx)
        # Put G12 cleanly centered with crisp readable font
        ax_grp.text(mid, 0.5, f"G{g}", ha="center", va="center",
                    fontsize=4.6 if (s1_idx - s0) < 25 else (5.1 if (s1_idx - s0) < 35 else 5.8), fontweight="bold", color=U.GROUP_TEXT_COLORS[g])

    # Render K = 2, 3, 4, 8
    x_arr = np.arange(n_ind)
    for row_i, (ax_k, k_val) in enumerate(zip(axes_k, ks_show)):
        qk = q_long[q_long["K"] == k_val].pivot(index="IID", columns="component", values="Q").loc[iids]
        comps = [f"C{c}" for c in range(1, k_val + 1)]
        bottom = np.zeros(n_ind, dtype=float)
        for comp in comps:
            vals = qk[comp].to_numpy(dtype=float)
            ax_k.bar(x_arr, vals, bottom=bottom, width=1.0, color=ADMIX_COMP_COLORS[comp], edgecolor="none", align="edge", rasterized=True)
            bottom += vals
        # Subtle breed vertical lines + stronger group vertical lines
        for _, s0, _ in breed_spans[1:]:
            ax_k.axvline(s0, color="white", lw=0.28, alpha=0.75, zorder=4)
        for _, s0, _ in grp_spans[1:]:
            ax_k.axvline(s0, color="#111111", lw=0.65, zorder=5)

        ax_k.set_xlim(0, n_ind)
        ax_k.set_ylim(0, 1.0)
        ax_k.set_yticks([0.0, 0.5, 1.0])
        ax_k.set_yticklabels(["0", "0.5", "1"], fontsize=5.4)
        ax_k.set_ylabel(rf"$K = {k_val}$", fontsize=7.0, fontweight="bold", labelpad=3.0)
        ax_k.spines["top"].set_visible(True)
        ax_k.spines["right"].set_visible(True)
        ax_k.spines["top"].set_color("#333333")
        ax_k.spines["right"].set_color("#333333")

        if row_i < 3:
            ax_k.set_xticks([])
        else:
            # Breed code ticks centered on each breed span (staggered slightly only if adjacent tiny spans)
            centers = [0.5 * (s0 + s1_idx) for _, s0, s1_idx in breed_spans]
            lbls = [c for c, _, _ in breed_spans]
            ax_k.set_xticks(centers)
            ax_k.set_xticklabels(lbls, rotation=90, fontsize=5.2)
            ax_k.tick_params(axis="x", length=2.0, pad=1.8)

    # Clean bottom G1-G12 legend
    g_handles = [Patch(facecolor=U.GROUP_COLORS[g], label=U.GROUP_NAMES[g]) for g in range(1, 13)]
    fig.legend(
        handles=g_handles, loc="lower center", bbox_to_anchor=(0.525, 0.008),
        ncol=4, frameon=False, fontsize=5.8, handlelength=1.0, handletextpad=0.32, columnspacing=0.9, labelspacing=0.24,
    )

    U.add_panel_label(fig, ax_a,   "A", dx=-0.056, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_grp, "B", dx=-0.056, dy=0.008, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. S3 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S3 text outside canvas: {outside}"

    U.save_figure(fig, "FigS3_ADMIXTURE", dpi=600)
    plt.close(fig)
    print("Fig. S3 final complete!")


if __name__ == "__main__":
    main()
