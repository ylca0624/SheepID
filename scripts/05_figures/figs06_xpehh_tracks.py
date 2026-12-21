#!/usr/bin/env python3
"""Build SheepID final Fig. S6 (FigS6_genomewide_XPEHH_tracks.png / .pdf):
  10-panel (A-J) genome-wide standardized selscan v3.1.0 XP-EHH tracks across the 10 focal
  selection candidate regions (+/-300 kb or +/-500 kb), with lead SNP vertical markers,
  norm_xpehh = 2.0 reference line, peak values, and official 50-kb genome-wide window tiers.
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

import common as U


# (letter, locus_code, gene_label, primary_group, primary_lbl, secondary_group, secondary_lbl, half_win_kb, peak_col)
PANEL_SPECS = [
    ("A", "01_TBXT",      "TBXT",               "01_FatRumped4_vs_MongolianFatTailed8", "4 Fat-rumped vs 8 Mongolian",
     None, None, 300, "max_norm_pm100kb"),
    ("B", "07_EXT2_ALX4", "EXT2\u2013ALX4",     "03_Tan_vs_Other7MongolianFatTailed",   "Tan vs 7 Mongolian",
     None, None, 500, "max_norm_pm100kb"),
    ("C", "13_DIO2_TSHR", "DIO2\u2013TSHR",     "03_Tan_vs_Other7MongolianFatTailed",   "Tan vs 7 Mongolian",
     None, None, 300, "max_norm_pm100kb"),
    ("D", "03_B4GALNT2",  "B4GALNT2\u2013IGF2BP1", "04_Dman_vs_Sardi",                  "D'man vs Sardi",
     None, None, 300, "max_norm_pm100kb"),
    ("E", "10_RXFP2",     "RXFP2",              "05_Dman_vs_Timahdite",                 "D'man vs Timahdite",
     None, None, 300, "max_norm_pm100kb"),
    ("F", "02_SLC45A2",   "SLC45A2",            "06_Timahdite_vs_Sardi",                "TIM vs SAR",
     "07_Timahdite_vs_Dman", "TIM vs DMA", 300, "max_norm_pm100kb"),
    ("G", "06_EDN3",      "EDN3",               "06_Timahdite_vs_Sardi",                "Timahdite vs Sardi",
     None, None, 300, "max_norm_pm100kb"),
    ("H", "09_BNC2",      "BNC2",               "07_Timahdite_vs_Dman",                 "Timahdite vs D'man",
     None, None, 300, "max_norm_pm100kb"),
    ("I", "08_FGF7_FBN1", "FGF7\u2013FBN1",     "10_EastFriesian_vs_DairyMeade",        "EFR vs DME",
     "09_EastFriesian_vs_Other43", "EFR vs others", 500, "max_norm_pm100kb"),
    ("J", "11_PPARGC1A",  "PPARGC1A",           "12_SAMM_vs_Chahar",                    "SAM vs CHA",
     "11_SAMM_vs_Other43", "SAM vs others", 500, "max_norm_pm250kb"),
]


def _win_tier_str(row: pd.Series) -> str:
    p_best = float(row["win50k_pm100kb_best_perc_top"])
    if p_best <= 1.0:
        return "50-kb win: Top 1%"
    if p_best <= 5.0:
        return "50-kb win: Top 5%"
    pct = float(row["max_gw_pct_pm250kb"])
    return f"GW {pct:.2f}th pct"


def _rolling_bin_max(off_kb: np.ndarray, vals: np.ndarray, half_win_kb: int, step_kb: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(-half_win_kb, half_win_kb + step_kb, step_kb)
    mids, maxv = [], []
    for i in range(len(edges) - 1):
        m = (off_kb >= edges[i]) & (off_kb < edges[i + 1])
        if np.any(m):
            mids.append(0.5 * (edges[i] + edges[i + 1]))
            maxv.append(float(np.max(vals[m])))
    return np.array(mids), np.array(maxv)


def main() -> None:
    U.setup_rcparams()
    tr = pd.read_csv(U.IN_DIR / "v09_xpehh_tracks.tsv.gz", sep="\t")
    win = pd.read_csv(U.IN_DIR / "v09_xpehh_win50k.tsv", sep="\t")
    sm = pd.read_csv(U.IN_DIR / "v09_xpehh_summary.tsv", sep="\t").set_index(["group", "locus_code"])

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 240.0 * U.MM_TO_IN))
    gs = fig.add_gridspec(5, 2, left=0.088, right=0.980, top=0.922, bottom=0.046, wspace=0.18, hspace=0.42)

    axes = []
    for idx, spec in enumerate(PANEL_SPECS):
        letter, loc_code, gene_lbl, g1, g1_lbl, g2, g2_lbl, half_kb, pk_col = spec
        r_idx, c_idx = divmod(idx, 2)
        ax = fig.add_subplot(gs[r_idx, c_idx])
        axes.append((letter, ax))

        s1 = sm.loc[(g1, loc_code)]
        chrom = int(s1["chr"])
        sub1 = tr[(tr["group"] == g1) & (tr["locus_code"] == loc_code)]
        off1 = sub1["offset_bp"].to_numpy(dtype=float) / 1000.0
        val1 = sub1["norm_xpehh"].to_numpy(dtype=float)
        m1 = (off1 >= -half_kb) & (off1 <= half_kb)
        off1, val1 = off1[m1], val1[m1]

        ax.set_axisbelow(True)
        ax.grid(True, color=U.GRID_COLOR, lw=0.42, zorder=0)

        # Shade official 50-kb Top 1% / Top 5% windows in background
        w1 = win[(win["group"] == g1) & (win["locus_code"] == loc_code)]
        for wr in w1.itertuples(index=False):
            ws_kb = (float(wr.start) - float(wr.lead_pos)) / 1000.0
            we_kb = (float(wr.end) - float(wr.lead_pos)) / 1000.0
            if we_kb < -half_kb or ws_kb > half_kb:
                continue
            if float(wr.perc_top) <= 1.0:
                ax.axvspan(max(ws_kb, -half_kb), min(we_kb, half_kb), color=U.RED, alpha=0.09, lw=0, zorder=1)
            elif float(wr.perc_top) <= 5.0:
                ax.axvspan(max(ws_kb, -half_kb), min(we_kb, half_kb), color=U.GOLD, alpha=0.09, lw=0, zorder=1)

        ax.axhline(2.0, color="#666666", ls="--", lw=0.72, zorder=2)
        ax.axhline(0.0, color="#CCCCCC", ls="-", lw=0.45, zorder=1)
        ax.axvline(0.0, color="#222222", ls=":", lw=0.80, zorder=3)

        # Background points (norm_xpehh < 2) and signal points (>= 2), rasterized to keep PDF compact
        hi1 = val1 >= 2.0
        ax.scatter(off1[~hi1], val1[~hi1], s=2.0, color="#C8CFD8", alpha=0.42, linewidths=0, rasterized=True, zorder=2)
        ax.scatter(off1[hi1], val1[hi1], s=3.4, color=U.RED, alpha=0.68, linewidths=0, rasterized=True, zorder=4)
        bx1, by1 = _rolling_bin_max(off1, val1, half_kb, step_kb=10.0)
        ax.plot(bx1, by1, color=U.RED, lw=0.95, zorder=5)

        peak1 = float(s1[pk_col])
        tier1 = _win_tier_str(s1)

        if g2 is not None:
            s2 = sm.loc[(g2, loc_code)]
            sub2 = tr[(tr["group"] == g2) & (tr["locus_code"] == loc_code)]
            off2 = sub2["offset_bp"].to_numpy(dtype=float) / 1000.0
            val2 = sub2["norm_xpehh"].to_numpy(dtype=float)
            m2 = (off2 >= -half_kb) & (off2 <= half_kb)
            off2, val2 = off2[m2], val2[m2]
            hi2 = val2 >= 2.0
            ax.scatter(off2[hi2], val2[hi2], s=2.6, color=U.BLUE, alpha=0.48, linewidths=0, rasterized=True, zorder=3)
            bx2, by2 = _rolling_bin_max(off2, val2, half_kb, step_kb=10.0)
            ax.plot(bx2, by2, color=U.BLUE, ls="--", lw=0.90, zorder=5)
            peak2 = float(s2[pk_col])
            tier2 = _win_tier_str(s2)
            ymax = max(float(np.max(val1)), float(np.max(val2)), 4.5)
            ymin = min(float(np.min(val1)), float(np.min(val2)), -1.5)
            badge = (
                f"{g1_lbl}: peak +{peak1:.2f} ({tier1})\n"
                f"{g2_lbl}: peak +{peak2:.2f} ({tier2})"
            )
            title = f"{U.fmt_gene(gene_lbl)} (Chr {chrom}: {g1_lbl} / {g2_lbl})"
        else:
            ymax = max(float(np.max(val1)), 4.5)
            ymin = min(float(np.min(val1)), -1.5)
            win_tag = "\u00b1100 kb" if pk_col == "max_norm_pm100kb" else "\u00b1250 kb"
            badge = f"{win_tag} peak +{peak1:.2f} | {tier1}"
            title = f"{U.fmt_gene(gene_lbl)} (Chr {chrom}: {g1_lbl})"

        # Dynamic upper headroom so the badge NEVER overlaps data points
        y_top = ymax + max(1.6, (ymax - ymin) * 0.28)
        if letter == "F":
            y_top = max(y_top, 6.6)
        y_bot = max(ymin - 0.5, -3.5)
        ax.set_xlim(-half_kb - 12, half_kb + 12)
        ax.set_ylim(y_bot, y_top)
        ax.tick_params(labelsize=5.8)

        if half_kb == 500:
            ax.set_xticks([-500, -250, 0, 250, 500])
        else:
            ax.set_xticks([-300, -150, 0, 150, 300])

        if r_idx == 4:
            ax.set_xlabel("Distance from lead SNP (kb)", fontsize=6.4, labelpad=2.0)
        if c_idx == 0:
            ax.set_ylabel("Standardized XP-EHH", fontsize=6.3, labelpad=2.0)

        ax.set_title(title, fontsize=6.45, fontweight="bold", loc="left", pad=3.2)
        bx_pos, bx_ha = (0.98, "right") if letter == "F" else (0.02, "left")
        ax.text(
            bx_pos, 0.96, badge, transform=ax.transAxes, ha=bx_ha, va="top",
            fontsize=4.95, fontweight="bold", color="#222222",
            bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, pad=1.2, alpha=0.92),
            zorder=7,
        )

    for letter, ax in axes:
        U.add_panel_label(fig, ax, letter, dx=-0.056 if letter in "ACEGI" else -0.044, dy=0.008, fontsize=9.8)

    leg_handles = [
        Line2D([0], [0], color=U.RED, lw=1.2, label="Primary contrast (10-kb max; red pts \u2265 2.0)"),
        Line2D([0], [0], color=U.BLUE, ls="--", lw=1.1, label="Secondary contrast (10-kb max; blue pts \u2265 2.0; panels F, I, J)"),
        Line2D([0], [0], color="#666666", ls="--", lw=0.85, label="XP-EHH = 2.0"),
        Line2D([0], [0], color="#222222", ls=":", lw=0.9, label="Lead SNP (0 kb)"),
        Patch(facecolor=U.RED, alpha=0.18, edgecolor="none", label="Top 1% 50-kb window"),
        Patch(facecolor=U.GOLD, alpha=0.22, edgecolor="none", label="Top 5% 50-kb window"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=3, frameon=False, fontsize=5.65, handlelength=1.4, handletextpad=0.35, columnspacing=1.0,
    )

    outside = U.check_text_bounds(fig)
    print(f"Fig. S6 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S6 text outside canvas: {outside}"

    U.save_figure(fig, "FigS6_genomewide_XPEHH_tracks", dpi=600)
    plt.close(fig)
    print("Fig. S6 final complete!")


if __name__ == "__main__":
    main()
