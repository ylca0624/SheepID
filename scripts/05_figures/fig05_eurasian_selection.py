#!/usr/bin/env python3
"""Build SheepID final Fig. 5 (Fig5_eurasian_selection_signatures.png / .pdf; strictly v09 selscan + Beagle 5.5):
  A: TBXT 20-kb/5-kb scan (4 Fat-rumped vs 8 Mongolian fat-tailed) + ROH + Genes track
  B: EXT2-ALX4 scan (Tan vs 7 Mongolian fat-tailed) + ROH island + Genes track
  C: Standard selscan --ehh curves: EXT2-ALX4 (210.2 vs 35.4 kb) vs TBXT pooled (92.8 vs 8.2 kb)
     (NO 4-line grey XP-EHH box; pure target-enriched / alternative terms)
  D: Standard selscan --ehh DIO2-TSHR incomplete sweep in Tan sheep (105.8 vs 9.8 kb; NO left red box)
  E: Whole-autosome Beagle 5.5 25-SNP MST networks (TBXT H02 n=99 vs EXT2-ALX4 Tan-specific H06 n=31)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Wedge
import numpy as np
import pandas as pd

import common as U

CHR8_TBXT_GENES = [
    ("TBXT", "-", 95.8709, 95.8803, True),
    ("SFT2D1", "+", 96.012, 96.038, False),
    ("RPS6KA2", "-", 96.150, 96.360, False),
]
CHR15_EXT2_GENES = [
    ("ACCS", "+", 80.340, 80.360, True),
    ("EXT2", "+", 80.368, 80.508, True),
    ("ALX4", "-", 80.531, 80.577, True),
    ("CD82", "+", 80.806, 80.862, True),
    ("TSPAN18", "+", 80.955, 81.020, False),
]


def load_fig5_data() -> dict:
    return {
        "tracks": pd.read_csv(U.IN_DIR / "fig5_local_tracks.tsv", sep="\t"),
        "ehh_curves": pd.read_csv(U.IN_DIR / "v09_ehh_curves.tsv.gz", sep="\t"),
        "ehh_sum": pd.read_csv(U.IN_DIR / "v09_ehh_summary.tsv", sep="\t"),
        "hap_tbxt": pd.read_csv(U.IN_DIR / "v09_hap25_dir/01_TBXT_hap25_network.tsv", sep="\t"),
        "hap_ext2": pd.read_csv(U.IN_DIR / "v09_hap25_dir/07_EXT2_ALX4_hap25_network.tsv", sep="\t"),
    }


def draw_gene_bar(ax: plt.Axes, y: float, gs: float, ge: float, color: str, h: float = 0.28) -> None:
    ax.plot([gs, ge], [y, y], color=color, lw=1.0, zorder=3)
    w = max(ge - gs, 0.008)
    ax.add_patch(Rectangle((gs, y - h / 2), w, h, facecolor=color, edgecolor="none", zorder=4))


def draw_panel_a(ax_top: plt.Axes, ax_mid: plt.Axes, ax_gene: plt.Axes, data: dict) -> None:
    tr = data["tracks"]
    sub = tr[(tr["locus_code"] == "01_TBXT") & (tr["comparison"] == "FatRump4_vs_MongolianFatTail")].sort_values("win_mid_bp")
    x = sub["win_mid_bp"].to_numpy(dtype=float) / 1e6
    ln_pi = sub["ln_pi_ref_over_target"].to_numpy(dtype=float)
    fst = sub["hudson_FST"].to_numpy(dtype=float)
    roh_t = sub["roh_rate_target"].to_numpy(dtype=float) * 100.0
    roh_r = sub["roh_rate_ref"].to_numpy(dtype=float) * 100.0

    lead_mb, miss_mb = 95.895075, 95.879358
    xmin, xmax = 95.40, 96.39

    ax_top.set_axisbelow(True)
    ax_top.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    l1 = ax_top.plot(x, ln_pi, color=U.RED, lw=1.15, zorder=4)
    ax_top.fill_between(x, 0, np.maximum(ln_pi, 0), color=U.RED, alpha=0.14, lw=0, zorder=2)
    ax_top.axhline(0, color="#CCCCCC", lw=0.5, zorder=1)
    ax_top.axvline(lead_mb, color=U.RED, ls="--", lw=0.75, zorder=3)
    ax_top.axvline(miss_mb, color=U.GOLD, ls=":", lw=0.95, zorder=3)

    ax_top.set_xlim(xmin, xmax)
    ax_top.set_ylim(-0.30, 3.05)
    ax_top.set_yticks([0, 1, 2])
    ax_top.tick_params(axis="x", labelbottom=False, length=2.0)
    ax_top.tick_params(axis="y", colors=U.RED, labelsize=5.8)
    ax_top.set_ylabel(r"$\ln(\pi_{\mathrm{Mong}}/\pi_{\mathrm{FR4}})$", color=U.RED, fontsize=6.3, labelpad=1.5)
    ax_top.set_title(U.fmt_gene("TBXT") + ": 4 Fat-rumped (n = 59) vs 8 Mongolian fat-tailed (n = 356)",
                     fontsize=6.3, fontweight="bold", loc="left", pad=4.0)

    ax_r = ax_top.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(U.BLUE)
    ax_r.spines["right"].set_linewidth(0.55)
    l2 = ax_r.plot(x, fst, color=U.BLUE, ls="--", lw=0.95, zorder=5)
    ax_r.set_ylim(-0.06, 0.78)
    ax_r.set_yticks([0.0, 0.3, 0.6])
    ax_r.tick_params(axis="y", colors=U.BLUE, labelsize=5.8)
    ax_r.set_ylabel(r"Hudson $F_{\mathrm{ST}}$", color=U.BLUE, fontsize=6.3, labelpad=1.5)

    ax_top.annotate("Lead 8:95895075:T>C", xy=(lead_mb, 2.38), xytext=(95.98, 2.74),
                    ha="left", va="center", fontsize=5.0, fontweight="bold", color=U.RED,
                    arrowprops=dict(arrowstyle="->", color=U.RED, lw=0.6, shrinkA=1.0, shrinkB=2.0), zorder=8)
    ax_top.annotate(U.fmt_gene("TBXT") + r" p.G112W ($r^2 = 0.9531$)", xy=(miss_mb, 1.85), xytext=(95.42, 2.58),
                    ha="left", va="center", fontsize=5.0, fontweight="bold", color="#9C6200",
                    arrowprops=dict(arrowstyle="->", color=U.GOLD, lw=0.7, shrinkA=1.0, shrinkB=2.0),
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88), zorder=8)
    ax_top.text(0.015, 0.63, r"Peak $\ln\pi = 2.40$, $D = -2.79$, $F_{\mathrm{ST}} = 0.5900$",
                transform=ax_top.transAxes, ha="left", va="top", fontsize=4.55,
                color="#222222", bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, pad=0.85, alpha=0.92), zorder=7)
    ax_top.legend(l1 + l2, [r"$\ln\pi$ ratio", r"$F_{\mathrm{ST}}$"],
                  loc="upper right", bbox_to_anchor=(0.99, 0.64), frameon=False,
                  fontsize=4.9, handlelength=1.2, handletextpad=0.3)

    ax_mid.set_axisbelow(True)
    ax_mid.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax_mid.fill_between(x, 0, roh_t, color=U.RED, alpha=0.22, lw=0, zorder=2)
    ax_mid.plot(x, roh_t, color=U.RED, lw=1.0, zorder=4)
    ax_mid.plot(x, roh_r, color=U.BLUE, ls="--", lw=0.85, zorder=3)
    ax_mid.axvline(lead_mb, color=U.RED, ls="--", lw=0.7, zorder=3)
    ax_mid.axvline(miss_mb, color=U.GOLD, ls=":", lw=0.9, zorder=3)
    ax_mid.text(0.98, 0.78, "ROH \u2265 0.5 Mb: 0\u20131.7%", transform=ax_mid.transAxes,
                ha="right", va="top", fontsize=5.0, fontweight="bold", color="#444444",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88), zorder=6)
    ax_mid.set_xlim(xmin, xmax)
    ax_mid.set_ylim(-1.0, 40.0)
    ax_mid.set_yticks([0, 20, 40])
    ax_mid.tick_params(axis="x", labelbottom=False, length=2.0)
    ax_mid.tick_params(axis="y", labelsize=5.6)
    ax_mid.set_ylabel("ROH \u22650.5\nMb (%)", fontsize=5.5, labelpad=2.0)

    ax_gene.axvline(lead_mb, color=U.RED, ls="--", lw=0.7, zorder=2)
    ax_gene.axvline(miss_mb, color=U.GOLD, ls=":", lw=0.9, zorder=2)
    for gname, _, gs, ge, hi in CHR8_TBXT_GENES:
        draw_gene_bar(ax_gene, 0.52, gs, ge, U.RED if hi else "#A6B0BC", h=0.34 if hi else 0.22)
    ax_gene.text(95.855, 0.52, "\u2190 " + U.fmt_gene("TBXT"), ha="right", va="center", fontsize=5.4, fontweight="bold", color=U.RED, zorder=7)
    ax_gene.text(96.025, 0.14, U.fmt_gene("SFT2D1"), ha="center", va="center", fontsize=4.5, color="#666666")
    ax_gene.text(96.255, 0.14, U.fmt_gene("RPS6KA2"), ha="center", va="center", fontsize=4.5, color="#666666")
    ax_gene.set_xlim(xmin, xmax)
    ax_gene.set_ylim(0, 1.0)
    ax_gene.set_yticks([])
    ax_gene.set_xticks([95.4, 95.6, 95.8, 96.0, 96.2, 96.4])
    ax_gene.tick_params(axis="x", labelsize=5.8)
    ax_gene.set_ylabel("Genes", fontsize=5.6, labelpad=2.5)
    ax_gene.set_xlabel("Chromosome 8 position (Mb)", fontsize=6.3, labelpad=2.0)


def draw_panel_b(ax_top: plt.Axes, ax_mid: plt.Axes, ax_gene: plt.Axes, data: dict) -> None:
    tr = data["tracks"]
    sub = tr[(tr["locus_code"] == "07_EXT2_ALX4") & (tr["comparison"] == "Tan_vs_MongolianOther7")].sort_values("win_mid_bp")
    x = sub["win_mid_bp"].to_numpy(dtype=float) / 1e6
    ln_pi = sub["ln_pi_ref_over_target"].to_numpy(dtype=float)
    fst = sub["hudson_FST"].to_numpy(dtype=float)
    roh_t = sub["roh_rate_target"].to_numpy(dtype=float) * 100.0
    roh_r = sub["roh_rate_ref"].to_numpy(dtype=float) * 100.0

    lead_mb, eqtl_mb = 80.720046, 80.363326
    xmin, xmax = 79.72, 81.71

    ax_top.set_axisbelow(True)
    ax_top.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    l1 = ax_top.plot(x, ln_pi, color=U.RED, lw=1.15, zorder=4)
    ax_top.fill_between(x, 0, np.maximum(ln_pi, 0), color=U.RED, alpha=0.14, lw=0, zorder=2)
    ax_top.axhline(0, color="#CCCCCC", lw=0.5, zorder=1)
    ax_top.axvline(lead_mb, color=U.RED, ls="--", lw=0.75, zorder=3)
    ax_top.axvline(eqtl_mb, color=U.GREEN, ls=":", lw=0.95, zorder=3)

    ax_top.set_xlim(xmin, xmax)
    ax_top.set_ylim(-0.35, 4.15)
    ax_top.set_yticks([0, 1, 2, 3])
    ax_top.tick_params(axis="x", labelbottom=False, length=2.0)
    ax_top.tick_params(axis="y", colors=U.RED, labelsize=5.8)
    ax_top.set_ylabel(r"$\ln(\pi_{\mathrm{Mong}}/\pi_{\mathrm{Tan}})$", color=U.RED, fontsize=6.3, labelpad=1.5)
    ax_top.set_title(U.fmt_gene("EXT2\u2013ALX4") + ": Tan (n = 30) vs 7 Mongolian fat-tailed (n = 326)",
                     fontsize=6.3, fontweight="bold", loc="left", pad=4.0)

    ax_r = ax_top.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(U.BLUE)
    ax_r.spines["right"].set_linewidth(0.55)
    l2 = ax_r.plot(x, fst, color=U.BLUE, ls="--", lw=0.95, zorder=5)
    ax_r.set_ylim(-0.04, 0.50)
    ax_r.set_yticks([0.0, 0.2, 0.4])
    ax_r.tick_params(axis="y", colors=U.BLUE, labelsize=5.8)
    ax_r.set_ylabel(r"Hudson $F_{\mathrm{ST}}$", color=U.BLUE, fontsize=6.3, labelpad=1.5)

    ax_top.annotate("Lead 15:80720046:G>A\n(Tan 65.0% vs 0%)", xy=(lead_mb, 1.85), xytext=(80.93, 3.55),
                    ha="left", va="center", fontsize=4.85, fontweight="bold", color=U.RED,
                    arrowprops=dict(arrowstyle="->", color=U.RED, lw=0.6, shrinkA=1.0, shrinkB=2.0), zorder=8)
    ax_top.annotate(U.fmt_gene("EXT2\u2013ACCS") + " cis-eQTL & sQTL", xy=(eqtl_mb, 1.90), xytext=(79.75, 3.65),
                    ha="left", va="center", fontsize=4.85, fontweight="bold", color=U.GREEN,
                    arrowprops=dict(arrowstyle="->", color=U.GREEN, lw=0.7, shrinkA=1.0, shrinkB=2.0),
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.88), zorder=8)
    # Place summary stats cleanly in open right zone above low tail (x > 81.05, y ~ 2.4) away from blue dashed peak!
    ax_r.text(0.99, 0.64, r"Peak $\ln\pi = 3.43$, $D = -2.55$, $F_{\mathrm{ST}} = 0.3731$",
              transform=ax_r.transAxes, ha="right", va="top", fontsize=4.5,
              color="#222222", bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, pad=0.85, alpha=0.94), zorder=9)

    ax_mid.set_axisbelow(True)
    ax_mid.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax_mid.fill_between(x, 0, roh_t, color=U.RED, alpha=0.22, lw=0, zorder=2)
    ax_mid.plot(x, roh_t, color=U.RED, lw=1.05, zorder=4)
    ax_mid.plot(x, roh_r, color=U.BLUE, ls="--", lw=0.85, zorder=3)
    ax_mid.axvline(lead_mb, color=U.RED, ls="--", lw=0.7, zorder=3)
    ax_mid.axvline(eqtl_mb, color=U.GREEN, ls=":", lw=0.9, zorder=3)
    ax_mid.text(0.98, 0.88, "33.3% vs 0.9% (Mongolian)\n/ 3.5% (others), FDR < 0.001",
                transform=ax_mid.transAxes, ha="right", va="top", fontsize=4.75,
                fontweight="bold", color=U.RED, bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88), zorder=6)
    ax_mid.set_xlim(xmin, xmax)
    ax_mid.set_ylim(-1.0, 41.0)
    ax_mid.set_yticks([0, 20, 40])
    ax_mid.tick_params(axis="x", labelbottom=False, length=2.0)
    ax_mid.tick_params(axis="y", labelsize=5.6)
    ax_mid.set_ylabel("ROH \u22650.5\nMb (%)", fontsize=5.5, labelpad=2.0)

    ax_gene.axvline(lead_mb, color=U.RED, ls="--", lw=0.7, zorder=2)
    ax_gene.axvline(eqtl_mb, color=U.GREEN, ls=":", lw=0.9, zorder=2)
    for gname, _, gs, ge, hi in CHR15_EXT2_GENES:
        col = U.RED if gname in ("EXT2", "ALX4") else (U.GREEN if gname == "ACCS" else (U.BLUE if gname == "CD82" else "#A6B0BC"))
        draw_gene_bar(ax_gene, 0.58, gs, ge, col, h=0.30 if hi else 0.20)
    ax_gene.text(80.32, 0.58, U.fmt_gene("ACCS"), ha="right", va="center", fontsize=4.7, fontweight="bold", color=U.GREEN)
    ax_gene.text(80.43, 0.16, U.fmt_gene("EXT2") + " \u2192", ha="center", va="center", fontsize=5.0, fontweight="bold", color=U.RED)
    ax_gene.text(80.54, 0.88, "\u2190 " + U.fmt_gene("ALX4"), ha="center", va="center", fontsize=5.0, fontweight="bold", color=U.RED)
    ax_gene.text(80.83, 0.16, U.fmt_gene("CD82"), ha="center", va="center", fontsize=4.9, fontweight="bold", color=U.BLUE)
    ax_gene.text(81.03, 0.58, U.fmt_gene("TSPAN18"), ha="left", va="center", fontsize=4.5, color="#666666")
    ax_gene.set_xlim(xmin, xmax)
    ax_gene.set_ylim(0, 1.0)
    ax_gene.set_yticks([])
    ax_gene.set_xticks([80.0, 80.4, 80.8, 81.2, 81.6])
    ax_gene.tick_params(axis="x", labelsize=5.8)
    ax_gene.set_ylabel("Genes", fontsize=5.6, labelpad=2.5)
    ax_gene.set_xlabel("Chromosome 15 position (Mb)", fontsize=6.3, labelpad=2.0)


def draw_panel_c(ax: plt.Axes, data: dict) -> None:
    """Standard selscan --ehh curves (NO 4-line grey XP-EHH box; target-enriched / alternative)."""
    ec, es = data["ehh_curves"], data["ehh_sum"]
    ext = ec[(ec["locus"] == "07_EXT2_ALX4") & (ec["group"] == "03_Tan_vs_Other7MongolianFatTailed") & (ec["role"] == "lead") & (ec["subset"] == "target")].sort_values("offset_kb")
    tbx = ec[(ec["locus"] == "01_TBXT") & (ec["group"] == "01_FatRumped4_vs_MongolianFatTailed8") & (ec["role"] == "lead") & (ec["subset"] == "pooled")].sort_values("offset_kb")

    ext_s = es[(es["locus"] == "07_EXT2_ALX4") & (es["group"] == "03_Tan_vs_Other7MongolianFatTailed") & (es["role"] == "lead") & (es["subset"] == "target")].iloc[0]
    tbx_s = es[(es["locus"] == "01_TBXT") & (es["group"] == "01_FatRumped4_vs_MongolianFatTailed8") & (es["role"] == "lead") & (es["subset"] == "pooled")].iloc[0]
    assert abs(float(ext_s["iHH_cutoff005_target_enriched_kb"]) - 210.17) < 0.1
    assert abs(float(tbx_s["iHH_cutoff005_target_enriched_kb"]) - 92.76) < 0.1

    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.75, zorder=1)

    ax.plot(ext["offset_kb"], ext["EHH_target_enriched"], color=U.RED, lw=1.35, zorder=5,
            label=U.fmt_gene("EXT2\u2013ALX4") + f" Tan target-enriched (n = 39; iHH = {ext_s['iHH_cutoff005_target_enriched_kb']:.1f} kb)")
    ax.plot(tbx["offset_kb"], tbx["EHH_target_enriched"], color=U.GOLD, lw=1.35, zorder=4,
            label=U.fmt_gene("TBXT") + f" pooled target-enriched (n = 111; iHH = {tbx_s['iHH_cutoff005_target_enriched_kb']:.1f} kb)")
    ax.plot(ext["offset_kb"], ext["EHH_alternative"], color=U.RED, ls="--", lw=0.95, alpha=0.80, zorder=3,
            label=U.fmt_gene("EXT2\u2013ALX4") + f" Tan alternative (n = 21; {ext_s['iHH_cutoff005_alternative_kb']:.1f} kb)")
    ax.plot(tbx["offset_kb"], tbx["EHH_alternative"], color=U.GOLD, ls="--", lw=0.95, alpha=0.85, zorder=2,
            label=U.fmt_gene("TBXT") + f" pooled alternative (n = 719; {tbx_s['iHH_cutoff005_alternative_kb']:.1f} kb)")

    ax.set_xlim(-305, 305)
    ax.set_ylim(-0.03, 1.32)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.tick_params(labelsize=6.0)
    ax.set_xlabel("Distance from lead SNP (kb)", fontsize=6.6, labelpad=2.0)
    ax.set_ylabel("Extended haplotype homozygosity (EHH)", fontsize=6.4, labelpad=2.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995),
              fontsize=4.65, handlelength=1.25, handletextpad=0.30, labelspacing=0.22,
              frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)


def draw_panel_d(ax: plt.Axes, data: dict) -> None:
    """Standard selscan --ehh DIO2-TSHR in Tan sheep (NO left red box)."""
    ec, es = data["ehh_curves"], data["ehh_sum"]
    dio = ec[(ec["locus"] == "13_DIO2_TSHR") & (ec["group"] == "03_Tan_vs_Other7MongolianFatTailed") & (ec["role"] == "lead") & (ec["subset"] == "target")].sort_values("offset_kb")
    dio_s = es[(es["locus"] == "13_DIO2_TSHR") & (es["group"] == "03_Tan_vs_Other7MongolianFatTailed") & (es["role"] == "lead") & (es["subset"] == "target")].iloc[0]
    assert abs(float(dio_s["iHH_cutoff005_target_enriched_kb"]) - 105.83) < 0.1

    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.75, zorder=1)
    ax.axvline(50.1, color=U.GOLD, ls="-", lw=1.05, alpha=0.9, zorder=3)

    ax.plot(dio["offset_kb"], dio["EHH_target_enriched"], color=U.RED, lw=1.35, zorder=5,
            label=f"Tan target-enriched (n = 24, 40.0%; iHH = {dio_s['iHH_cutoff005_target_enriched_kb']:.1f} kb)")
    ax.plot(dio["offset_kb"], dio["EHH_alternative"], color=U.BLUE, ls="--", lw=1.1, zorder=4,
            label=f"Tan alternative (n = 36, 60.0%; iHH = {dio_s['iHH_cutoff005_alternative_kb']:.1f} kb)")

    ax.annotate(U.fmt_gene("DIO2") + " p.D101G / p.A98G\n" + r"($r^2 = 0.6218$ / $0.5833$)" + "\n& thyroid cis-eQTL",
                xy=(50.1, 0.56), xytext=(95, 0.56), ha="left", va="center",
                fontsize=4.75, fontweight="bold", color="#9C6200",
                arrowprops=dict(arrowstyle="->", color=U.GOLD, lw=0.8, shrinkA=1.0, shrinkB=2.0),
                bbox=dict(facecolor="white", edgecolor="#F5D593", lw=0.45, boxstyle="round,pad=0.2", alpha=0.93), zorder=7)

    ax.set_xlim(-305, 305)
    ax.set_ylim(-0.03, 1.24)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.tick_params(labelsize=6.0)
    ax.set_xlabel("Distance from lead SNP (kb)", fontsize=6.6, labelpad=2.0)
    ax.set_ylabel("Extended haplotype homozygosity (EHH)", fontsize=6.4, labelpad=2.0)
    ax.set_title(U.fmt_gene("DIO2\u2013TSHR") + " in Tan sheep", fontsize=6.8, fontweight="bold", loc="left", pad=3.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995),
              fontsize=4.85, handlelength=1.3, handletextpad=0.35,
              frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)


def _plot_mst_network(
    ax: plt.Axes,
    hap_df: pd.DataFrame,
    locus_code: str,
    breed_colors: dict[str, str],
    title: str,
    callouts: list[tuple[str, tuple[float, float], str, str, str]],
) -> None:
    nodes = hap_df[(hap_df["locus_code"] == locus_code) & (hap_df["section"] == "haplotype_nodes")].copy().reset_index(drop=True)
    edges = hap_df[(hap_df["locus_code"] == locus_code) & (hap_df["section"] == "mst_edges")].copy().reset_index(drop=True)

    adj: dict[str, list[tuple[str, float]]] = {nid: [] for nid in nodes["node_or_site_id"]}
    for r in edges.itertuples(index=False):
        u, v, d = str(r.node_or_site_id), str(r.target_node_id), max(float(r.pos_or_hamming_dist), 1.0)
        if u in adj and v in adj:
            adj[u].append((v, d))
            adj[v].append((u, d))

    rng = np.random.default_rng(42 if locus_code == "01_TBXT" else 77)
    n_ids = list(nodes["node_or_site_id"])
    te_map = dict(zip(nodes["node_or_site_id"], nodes["carries_target_lead_allele"].astype(int)))
    cnt_map = dict(zip(nodes["node_or_site_id"], nodes["hap_count_total"].astype(int)))
    comp_map = dict(zip(nodes["node_or_site_id"], nodes["breed_composition"].astype(str)))

    te_hub = nodes[nodes["carries_target_lead_allele"] == 1].sort_values("hap_count_total", ascending=False).iloc[0]["node_or_site_id"]
    alt_hub = nodes[nodes["carries_target_lead_allele"] == 0].sort_values("hap_count_total", ascending=False).iloc[0]["node_or_site_id"]
    pos = {}
    for nid in n_ids:
        if nid == alt_hub:
            pos[nid] = np.array([-1.35, 0.0])
        elif nid == te_hub:
            pos[nid] = np.array([1.35, 0.0])
        else:
            x0 = 1.25 + rng.uniform(-0.75, 0.85) if te_map[nid] == 1 else -1.15 + rng.uniform(-0.85, 0.95)
            pos[nid] = np.array([x0, rng.uniform(-0.95, 0.95)])

    for _ in range(180):
        forces = {nid: np.zeros(2) for nid in n_ids}
        for u in n_ids:
            for v, w in adj[u]:
                dvec = pos[v] - pos[u]
                dist = max(float(np.hypot(dvec[0], dvec[1])), 1e-4)
                target = 0.28 + 0.035 * min(w, 12.0)
                forces[u] += 0.08 * (dist - target) * (dvec / dist)
        for i in range(len(n_ids)):
            for j in range(i + 1, len(n_ids)):
                u, v = n_ids[i], n_ids[j]
                dvec = pos[u] - pos[v]
                dist = max(float(np.hypot(dvec[0], dvec[1])), 0.05)
                if dist < 0.75:
                    f = 0.018 / (dist * dist)
                    forces[u] += f * (dvec / dist)
                    forces[v] -= f * (dvec / dist)
        for nid in n_ids:
            if nid in (alt_hub, te_hub):
                continue
            pos[nid] += np.clip(forces[nid], -0.15, 0.15)
            pos[nid][0] += 0.02 * (1.2 if te_map[nid] == 1 else -1.1 - pos[nid][0]) * 0.25

    radii = {nid: 0.065 + 0.024 * np.sqrt(cnt_map[nid]) for nid in n_ids}
    pos = U.relax_mst_positions(pos, radii, min_gap=0.055, iters=400)

    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    ax.set_aspect("equal")
    ax.set_xlim(xs.min() - 0.55, xs.max() + 0.55)
    ax.set_ylim(ys.min() - 0.52, ys.max() + 0.52)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#D5D5D5")
        sp.set_linewidth(0.55)

    for r in edges.itertuples(index=False):
        u, v = str(r.node_or_site_id), str(r.target_node_id)
        if u in pos and v in pos:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#B5B5B5", lw=0.65, zorder=1)

    for nid in n_ids:
        cx, cy = pos[nid]
        rad = radii[nid]
        parts = list(U.parse_breed_comp(comp_map[nid]).items())
        tot = sum(c for _, c in parts)
        ang = 90.0
        for b, c in parts:
            d_ang = 360.0 * c / tot
            col = breed_colors.get(b, "#A8B4C4")
            ax.add_patch(Wedge((cx, cy), rad, ang, ang + d_ang, facecolor=col, edgecolor="white", lw=0.35, zorder=3))
            ang += d_ang
        ec = U.RED if te_map[nid] == 1 else "#444444"
        ax.add_patch(plt.Circle((cx, cy), rad, facecolor="none", edgecolor=ec, lw=1.15 if te_map[nid] == 1 else 0.5, zorder=4))

    for target_suffix, rel_xy, txt, col, ha in callouts:
        match = [nid for nid in n_ids if nid.endswith(target_suffix)]
        assert len(match) == 1
        nid = match[0]
        cx, cy = pos[nid]
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        tx = xlim[0] + rel_xy[0] * (xlim[1] - xlim[0])
        ty = ylim[0] + rel_xy[1] * (ylim[1] - ylim[0])
        ax.annotate(txt, xy=(cx, cy), xytext=(tx, ty), ha=ha, va="center",
                    fontsize=4.95, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.65, shrinkA=1.5, shrinkB=radii[nid] * 18),
                    bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, pad=1.1, alpha=0.93), zorder=8)

    ax.set_title(title, fontsize=6.6, fontweight="bold", loc="left", pad=3.5)


def draw_panel_e(axes: tuple[plt.Axes, plt.Axes], data: dict) -> None:
    ax_l, ax_r = axes
    bcols_tbxt = {
        "Duolang": "#9B1C1C", "Kazakh": U.RED, "Altay": U.CORAL, "Bashibai": U.GOLD,
        "Hu": U.BLUE, "Tan": "#5A8CC4", "Ujimqin": U.LIGHTBLUE,
    }
    _plot_mst_network(
        ax_l, data["hap_tbxt"], "01_TBXT", bcols_tbxt,
        title=U.fmt_gene("TBXT") + " 25-SNP network",
        callouts=[
            ("_H02", (0.97, 0.88), "Shared fat-rumped H02 (n = 99;\n97/106 target-enriched)", U.RED, "right"),
            ("_H01", (0.03, 0.12), "Alternative H01 (n = 249)", U.BLUE, "left"),
        ],
    )
    leg_l = [
        Patch(facecolor="#9B1C1C", label="DUL"), Patch(facecolor=U.RED, label="KAZ"),
        Patch(facecolor=U.CORAL, label="ALT"), Patch(facecolor=U.GOLD, label="BSB"),
        Patch(facecolor=U.BLUE, label="Mongolian (8)"),
    ]
    ax_l.legend(handles=leg_l, loc="lower right", bbox_to_anchor=(0.99, 0.01), ncol=3,
                fontsize=4.55, frameon=True, facecolor="white", edgecolor="#DDDDDD",
                handletextpad=0.25, columnspacing=0.45, borderpad=0.2)

    bcols_ext = {
        "Tan": U.RED, "Hu": U.BLUE, "Ujimqin": U.LIGHTBLUE,
        "Small Tail Han": "#95B2D6", "Sunit": "#B5CBE3",
    }
    _plot_mst_network(
        ax_r, data["hap_ext2"], "07_EXT2_ALX4", bcols_ext,
        title=U.fmt_gene("EXT2\u2013ALX4") + " 25-SNP network",
        callouts=[
            ("_H06", (0.97, 0.88), "Tan-specific H06 (n = 31;\n39/39 Tan target-enriched)", U.RED, "right"),
            ("_H01", (0.03, 0.11), "Alternative H01\n(n = 80)", U.BLUE, "left"),
        ],
    )
    leg_r = [
        Patch(facecolor=U.RED, label="Tan (30)"),
        Patch(facecolor=U.BLUE, label="Other 7 Mongolian fat-tailed (326)"),
    ]
    ax_r.legend(handles=leg_r, loc="lower right", bbox_to_anchor=(0.99, 0.01), ncol=1,
                fontsize=4.65, frameon=True, facecolor="white", edgecolor="#DDDDDD",
                handletextpad=0.3, borderpad=0.22)


def main() -> None:
    U.setup_rcparams()
    data = load_fig5_data()

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 214.0 * U.MM_TO_IN))
    gs_outer = fig.add_gridspec(3, 1, height_ratios=[1.26, 0.90, 0.96],
                                left=0.088, right=0.935, top=0.968, bottom=0.030, hspace=0.30)

    gs_ab = gs_outer[0].subgridspec(1, 2, wspace=0.28)
    gs_a = gs_ab[0].subgridspec(3, 1, height_ratios=[2.2, 0.95, 0.72], hspace=0.06)
    gs_b = gs_ab[1].subgridspec(3, 1, height_ratios=[2.2, 0.95, 0.72], hspace=0.06)
    ax_a1, ax_a2, ax_a3 = fig.add_subplot(gs_a[0]), fig.add_subplot(gs_a[1]), fig.add_subplot(gs_a[2])
    ax_b1, ax_b2, ax_b3 = fig.add_subplot(gs_b[0]), fig.add_subplot(gs_b[1]), fig.add_subplot(gs_b[2])

    gs_cd = gs_outer[1].subgridspec(1, 2, wspace=0.22)
    ax_c, ax_d = fig.add_subplot(gs_cd[0]), fig.add_subplot(gs_cd[1])

    gs_e = gs_outer[2].subgridspec(1, 2, wspace=0.08)
    ax_el, ax_er = fig.add_subplot(gs_e[0]), fig.add_subplot(gs_e[1])

    draw_panel_a(ax_a1, ax_a2, ax_a3, data)
    draw_panel_b(ax_b1, ax_b2, ax_b3, data)
    draw_panel_c(ax_c, data)
    draw_panel_d(ax_d, data)
    draw_panel_e((ax_el, ax_er), data)

    U.add_panel_label(fig, ax_a1, "A", dx=-0.075, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_b1, "B", dx=-0.055, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_c,  "C", dx=-0.075, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_d,  "D", dx=-0.055, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_el, "E", dx=-0.075, dy=0.010, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. 5 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. 5 text outside canvas: {outside}"

    U.save_figure(fig, "Fig5_eurasian_selection_signatures", dpi=600)
    plt.close(fig)
    print("Fig. 5 final complete!")


if __name__ == "__main__":
    main()
