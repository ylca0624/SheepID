#!/usr/bin/env python3
"""Build SheepID final Fig. S1 (FigS1_reference_population_diversity.png / .pdf):
  A: Sample size (n) across 44 breeds (colored by unified G1-G12 palette; no BioProject dot plot)
  B: Full-site sequencing depth (42,198,930 SNPs) per breed (individual jittered dots + breed mean + 12.88x dashed line)
  C: Genetic diversity per breed (observed Ho and sample-size-adjusted He paired dumbbell)
  D: Unbiased He and Ho across 3 breeding systems (Local / Chinese cultivated / Specialized commercial)
     with Kruskal-Wallis and pairwise Mann-Whitney U significance annotations.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

import common as U


def p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def load_figs1_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    s2 = pd.read_csv(U.TBL_DIR / "Table_S2.tsv", sep="\t")
    s1 = pd.read_csv(U.TBL_DIR / "Table_S1.tsv", sep="\t")
    s2["Group_id"] = s2["Group"].str.replace("G", "", regex=False).astype(int)
    s2 = s2.sort_values(["Group_id", "Code"]).reset_index(drop=True)
    assert len(s2) == 44 and len(s1) == 1289
    return s2, s1


def main() -> None:
    U.setup_rcparams()
    s2, s1 = load_figs1_data()
    y = np.arange(len(s2))
    gids = s2["Group_id"].to_numpy(dtype=int)
    bcols = [U.GROUP_COLORS[g] for g in gids]
    overall_depth = float(s1["Mean_depth"].mean())
    assert round(overall_depth, 2) == 12.88

    fig = plt.figure(figsize=(186.0 * U.MM_TO_IN, 232.0 * U.MM_TO_IN))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[3.65, 1.00],
                                left=0.175, right=0.985, top=0.968, bottom=0.042, hspace=0.18)

    gs_top = gs_outer[0].subgridspec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.12)
    ax_a = fig.add_subplot(gs_top[0])
    ax_b = fig.add_subplot(gs_top[1], sharey=ax_a)
    ax_c = fig.add_subplot(gs_top[2], sharey=ax_a)

    gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.22)
    ax_d1 = fig.add_subplot(gs_bot[0])
    ax_d2 = fig.add_subplot(gs_bot[1])

    # Group separator lines across A, B, C
    sep_ys = [i - 0.5 for i in range(1, 44) if gids[i] != gids[i - 1]]
    for ax in (ax_a, ax_b, ax_c):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=U.GRID_COLOR, lw=0.45, zorder=0)
        for sy in sep_ys:
            ax.axhline(sy, color="#DDDDDD", lw=0.55, ls="-", zorder=1)

    # --- Panel A: Sample size (n) ---
    n_vals = s2["n"].to_numpy(dtype=int)
    ax_a.barh(y, n_vals, height=0.72, color=bcols, edgecolor="none", zorder=3)
    for yi, nv in zip(y, n_vals):
        ax_a.text(nv + 2.5, yi, str(nv), ha="left", va="center", fontsize=4.9, color="#222222")
    ax_a.set_xlim(0, 212)
    ax_a.set_xticks([0, 50, 100, 150, 200])
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([f"{b} ({c})" for b, c in zip(s2["Breed"], s2["Code"])], fontsize=5.35)
    ax_a.set_ylim(43.7, -2.1)
    ax_a.tick_params(axis="y", length=0, pad=3.0)
    ax_a.tick_params(axis="x", labelsize=6.2)
    ax_a.set_xlabel("Sample size (n)", fontsize=7.0, labelpad=2.5)

    # Compact G1-G12 legend inside lower-right open area of Panel A? Wait: lower rows have small bars (10-55), so x=85..210 on y=15..43 is wide open!
    g_handles = [Patch(facecolor=U.GROUP_COLORS[g], label=U.GROUP_NAMES[g]) for g in range(1, 13)]
    ax_a.legend(handles=g_handles, loc="center right", bbox_to_anchor=(0.995, 0.44),
                ncol=1, fontsize=4.55, frameon=True, facecolor="white", edgecolor="#DDDDDD",
                framealpha=0.94, handlelength=0.9, handletextpad=0.32, labelspacing=0.24, borderpad=0.28)

    # --- Panel B: Full-site sequencing depth ---
    rng = np.random.default_rng(20261216)
    ax_b.axvline(overall_depth, color=U.RED, ls="--", lw=0.85, zorder=2)
    ax_b.text(overall_depth + 0.6, -1.25, f"Mean = {overall_depth:.2f}\u00d7", ha="left", va="center",
              fontsize=5.4, fontweight="bold", color=U.RED,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.88), zorder=6)

    b2y = dict(zip(s2["Code"], y))
    for yi, r in enumerate(s2.itertuples(index=False)):
        sub_d = s1.loc[s1["Code"] == r.Code, "Mean_depth"].to_numpy(dtype=float)
        jit = rng.uniform(-0.22, 0.22, size=len(sub_d))
        ax_b.scatter(sub_d, np.full_like(sub_d, yi) + jit, s=6.5, color=U.GROUP_COLORS[int(r.Group_id)],
                     alpha=0.36, edgecolors="none", zorder=3)
        ax_b.scatter([float(r.Mean_depth)], [yi], s=18, marker="D", color=U.GROUP_COLORS[int(r.Group_id)],
                     edgecolors="#111111", linewidths=0.45, zorder=5)

    ax_b.set_xlim(0, 44.5)
    ax_b.set_xticks([0, 10, 20, 30, 40])
    ax_b.tick_params(axis="y", labelleft=False, length=0)
    ax_b.tick_params(axis="x", labelsize=6.2)
    ax_b.set_xlabel("Sequencing depth (\u00d7, 42.20M SNPs)", fontsize=7.0, labelpad=2.5)
    b_leg = [
        Line2D([0], [0], marker="o", ls="none", color="none", markerfacecolor="#777777", alpha=0.5, markersize=3.8, label="Individual"),
        Line2D([0], [0], marker="D", ls="none", color="none", markerfacecolor="#555555", markeredgecolor="#111111", markeredgewidth=0.5, markersize=4.2, label="Breed mean"),
    ]
    ax_b.legend(handles=b_leg, loc="lower right", bbox_to_anchor=(0.99, 0.01), frameon=True,
                facecolor="white", edgecolor="#DDDDDD", fontsize=5.1, handletextpad=0.3)

    # --- Panel C: Genetic diversity Ho vs unbiased He ---
    ho = s2["Ho"].to_numpy(dtype=float)
    he = s2["He_unbiased"].to_numpy(dtype=float)
    for yi, hv, ev in zip(y, ho, he):
        ax_c.plot([hv, ev], [yi, yi], color="#999999", lw=0.8, zorder=2)
    ax_c.scatter(ho, y, s=16, marker="o", facecolors="white", edgecolors=U.BLUE, linewidths=0.95, zorder=4, label=r"$H_{\mathrm{o}}$")
    ax_c.scatter(he, y, s=18, marker="D", facecolors=U.RED, edgecolors="white", linewidths=0.3, zorder=5, label=r"Unbiased $H_{\mathrm{e}}$")
    ax_c.set_xlim(0.109, 0.232)
    ax_c.set_xticks([0.12, 0.15, 0.18, 0.21])
    ax_c.tick_params(axis="y", labelleft=False, length=0)
    ax_c.tick_params(axis="x", labelsize=6.2)
    ax_c.set_xlabel(r"Heterozygosity ($H_{\mathrm{o}}$ and unbiased $H_{\mathrm{e}}$)", fontsize=7.0, labelpad=2.5)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.985, 0.015), frameon=True,
                facecolor="white", edgecolor="#DDDDDD", fontsize=5.3, handletextpad=0.3)

    # --- Panel D: 3 breeding systems boxplots for unbiased He (left) and Ho (right) ---
    sys_ord = ["Local", "Chinese_cultivated", "Specialized_commercial"]
    sys_lbls = ["Local\n(24)", "Chinese\ncultivated (4)", "Specialized\ncommercial (16)"]

    for ax_d, col_name, ylabel_tex in [
        (ax_d1, "He_unbiased", r"Unbiased expected heterozygosity ($H_{\mathrm{e}}$)"),
        (ax_d2, "Ho",          r"Observed heterozygosity ($H_{\mathrm{o}}$)"),
    ]:
        vals_list = [s2.loc[s2["Breeding_system"] == sk, col_name].to_numpy(dtype=float) for sk in sys_ord]
        _, p_kw = kruskal(*vals_list)
        _, p_02 = mannwhitneyu(vals_list[0], vals_list[2], alternative="two-sided")
        _, p_12 = mannwhitneyu(vals_list[1], vals_list[2], alternative="two-sided")
        _, p_01 = mannwhitneyu(vals_list[0], vals_list[1], alternative="two-sided")

        ax_d.set_axisbelow(True)
        ax_d.grid(axis="y", color=U.GRID_COLOR, lw=0.45, zorder=0)
        bp = ax_d.boxplot(
            vals_list, positions=[0, 1, 2], widths=0.46, patch_artist=True, showfliers=False,
            medianprops=dict(color="#111111", lw=1.2),
            whiskerprops=dict(color="#555555", lw=0.75),
            capprops=dict(color="#555555", lw=0.75),
            boxprops=dict(lw=0.75),
        )
        for i, (sk, vs) in enumerate(zip(sys_ord, vals_list)):
            col = U.SYSTEM_COLORS[sk]
            bp["boxes"][i].set_facecolor(col)
            bp["boxes"][i].set_alpha(0.24)
            bp["boxes"][i].set_edgecolor(col)
            jit = rng.uniform(-0.14, 0.14, size=len(vs))
            ax_d.scatter(np.full_like(vs, i) + jit, vs, s=16, color=col, marker=U.SYSTEM_MARKERS[sk],
                         edgecolors="white", linewidths=0.35, alpha=0.92, zorder=4)

        ymax_d = max(v.max() for v in vals_list)
        ymin_d = min(v.min() for v in vals_list)
        span = ymax_d - ymin_d
        b1_y = ymax_d + 0.08 * span
        b2_y = ymax_d + 0.24 * span
        ax_d.plot([0, 0, 2, 2], [b1_y, b1_y + 0.03 * span, b1_y + 0.03 * span, b1_y], color="#333333", lw=0.7)
        ax_d.text(1.0, b1_y + 0.045 * span, f"{p_stars(p_02)} (P = {p_02:.2e})" if p_02 < 0.001 else f"{p_stars(p_02)} (P = {p_02:.4f})",
                  ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#222222")
        ax_d.text(0.02, 0.97, f"KW P = {p_kw:.2e}" if p_kw < 0.001 else f"KW P = {p_kw:.4f}",
                  transform=ax_d.transAxes, ha="left", va="top", fontsize=5.4, fontweight="bold", color="#222222",
                  bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, pad=1.0, alpha=0.92))
        ax_d.set_xlim(-0.55, 2.55)
        ax_d.set_ylim(ymin_d - 0.10 * span, b2_y + 0.18 * span)
        ax_d.set_xticks([0, 1, 2])
        ax_d.set_xticklabels(sys_lbls, fontsize=6.0)
        ax_d.tick_params(axis="y", labelsize=6.0)
        ax_d.set_ylabel(ylabel_tex, fontsize=6.5, labelpad=2.5)

    U.add_panel_label(fig, ax_a,  "A", dx=-0.160, dy=0.008, fontsize=10.5)
    U.add_panel_label(fig, ax_b,  "B", dx=-0.015, dy=0.008, fontsize=10.5)
    U.add_panel_label(fig, ax_c,  "C", dx=-0.015, dy=0.008, fontsize=10.5)
    U.add_panel_label(fig, ax_d1, "D", dx=-0.160, dy=0.010, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. S1 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S1 text outside canvas: {outside}"

    U.save_figure(fig, "FigS1_reference_population_diversity", dpi=600)
    plt.close(fig)
    print("Fig. S1 final complete!")


if __name__ == "__main__":
    main()
