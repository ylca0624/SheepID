#!/usr/bin/env python3
"""Build SheepID final Fig. 3 (Fig3_misidentification_patterns.png / .pdf):
  A: Per-breed recall (%) across 44 breeds (50K OvR-AFContrast + L2 logistic), Local (24),
     standard half-up 2-decimal callouts (TIM 56.25% -> 87.50%, OUL 9.68% -> 100%, LSB 71.88% -> 100%,
     DMA 89.66%, KAZ 93.75%, BSB/TAN 100%)
  B: Directed sister-breed misidentification flows across 4 regional complexes (Tibetan Plateau,
     Mongolian steppe, Southwest China, Moroccan with independent TIM/DMA/SAR nodes; NO bottom footer)
  C: Misidentified sheep (n) across 10 pairwise Hudson FST deciles (50K L2 logistic vs 10K MLP;
     ylim 0-112; NO right grey stats box)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd

import common as U


def load_fig3_data() -> dict:
    bdict = pd.read_csv(U.IN_DIR / "breed_dict_ch2.tsv", sep="\t")
    bdict["Breeding_system"] = bdict["display_group_order"].map(U.system_from_group)
    oof50 = pd.read_csv(U.IN_DIR / "oof_50k.tsv.gz", sep="\t")
    dec = pd.read_csv(U.IN_DIR / "fst_decile_models.tsv", sep="\t")

    rows = []
    for r in bdict.itertuples(index=False):
        sub = oof50[oof50["True_Breed"] == r.Breed]
        t1 = float((sub["Pred_Breed"] == r.Breed).mean())
        t2 = float(((sub["Pred_Breed"] == r.Breed) | (sub["Top2_Breed"] == r.Breed)).mean())
        rows.append({
            "Breed": U.clean_breed_name(r.Breed),
            "Code": r.Breed_code,
            "n": int(len(sub)),
            "Breeding_system": r.Breeding_system,
            "Top1": t1,
            "Top2": t2,
            "Group": int(r.display_group_order),
        })
    per_breed = pd.DataFrame(rows)
    sys_ord = {"Local": 0, "Chinese_cultivated": 1, "Specialized_commercial": 2}
    per_breed["sys_ord"] = per_breed["Breeding_system"].map(sys_ord)
    per_breed = per_breed.sort_values(["Top1", "Top2", "sys_ord", "Code"]).reset_index(drop=True)

    assert int((per_breed["Top1"] == 1.0).sum()) == 26
    assert int((per_breed["Top2"] == 1.0).sum()) == 36
    err50 = oof50[oof50["Pred_Breed"] != oof50["True_Breed"]]
    assert len(err50) == 96
    return {"per_breed": per_breed, "dec": dec}


def draw_panel_a(ax: plt.Axes, data: dict) -> None:
    df = data["per_breed"]
    x = np.arange(len(df))
    t1 = df["Top1"].to_numpy() * 100.0
    t2 = df["Top2"].to_numpy() * 100.0

    ax.set_axisbelow(True)
    ax.grid(axis="y", color=U.GRID_COLOR, lw=0.5, zorder=0)
    ax.axhline(100.0, color="#CCCCCC", ls=":", lw=0.65, zorder=1)

    for i in range(len(df)):
        if t2[i] - t1[i] > 0.2:
            ax.plot([x[i], x[i]], [t1[i], t2[i]], color="#999999", lw=1.0, zorder=2)

    for i, r in enumerate(df.itertuples(index=False)):
        ax.bar(i, 4.8, bottom=-7.5, width=0.82, color=U.SYSTEM_COLORS[r.Breeding_system], edgecolor="none", zorder=3, clip_on=False)

    ax.scatter(x, t2, s=26, marker="D", facecolors="white", edgecolors=U.RED, linewidths=1.0, zorder=4)
    ax.scatter(x, t1, s=24, marker="o", facecolors=U.BLUE, edgecolors="white", linewidths=0.45, zorder=5)

    code2i = {c: i for i, c in enumerate(df["Code"])}
    tim_t1 = U.fmt_half_up(t1[code2i["TIM"]], 2)
    tim_t2 = U.fmt_half_up(t2[code2i["TIM"]], 2)
    oul_t1 = U.fmt_half_up(t1[code2i["OUL"]], 2)
    lsb_t1 = U.fmt_half_up(t1[code2i["LSB"]], 2)
    dma_t1 = U.fmt_half_up(t1[code2i["DMA"]], 2)
    kaz_t1 = U.fmt_half_up(t1[code2i["KAZ"]], 2)
    assert oul_t1 == "9.68" and tim_t1 == "56.25" and tim_t2 == "87.50"
    assert lsb_t1 == "71.88" and dma_t1 == "89.66" and kaz_t1 == "93.75"

    callouts = [
        ("OUL", (code2i["OUL"], t1[code2i["OUL"]]), (code2i["OUL"] + 2.0, 17.5), f"OUL: {oul_t1}% \u2192 100%", U.RED, "left"),
        ("TIM", (code2i["TIM"], t1[code2i["TIM"]]), (code2i["TIM"] + 2.0, 42.0), f"TIM: {tim_t1}% \u2192 {tim_t2}%", U.RED, "left"),
        ("LSB", (code2i["LSB"], t1[code2i["LSB"]]), (code2i["LSB"] + 2.0, 58.0), f"LSB: {lsb_t1}% \u2192 100%", U.RED, "left"),
        ("DMA", (code2i["DMA"], t1[code2i["DMA"]]), (code2i["DMA"] + 2.2, 74.5), f"DMA: {dma_t1}%", U.BLUE, "left"),
        ("KAZ", (code2i["KAZ"], t1[code2i["KAZ"]]), (code2i["KAZ"] + 0.5, 81.0), f"KAZ: {kaz_t1}%", U.BLUE, "center"),
        ("BSB", (code2i["BSB"], 100.0), (code2i["BSB"], 112.5), "BSB (100%)", U.BLUE, "center"),
        ("TAN", (code2i["TAN"], 100.0), (code2i["TAN"], 112.5), "TAN (100%)", U.BLUE, "center"),
    ]
    for _, xy, xytext, txt, col, ha in callouts:
        ax.annotate(
            txt, xy=xy, xytext=xytext, ha=ha, va="center", fontsize=6.0, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.65, shrinkA=1.5, shrinkB=2.8),
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88), zorder=7,
        )

    ax.set_xlim(-0.85, 43.85)
    ax.set_ylim(-8.0, 121.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(df["Code"], rotation=90, fontsize=5.7)
    ax.tick_params(axis="x", pad=2.0, length=0)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_ylabel("Per-breed recall (%)", fontsize=7.8, labelpad=3.0)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=U.BLUE, markersize=5.2, label="Top-1 recall (26/44 = 100%)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=U.RED, markeredgewidth=1.0, markersize=4.8, label="Top-2 recall (36/44 = 100%)"),
        Patch(facecolor=U.SYSTEM_COLORS["Specialized_commercial"], label="Specialized commercial (16)"),
        Patch(facecolor=U.SYSTEM_COLORS["Chinese_cultivated"], label="Chinese cultivated (4)"),
        Patch(facecolor=U.SYSTEM_COLORS["Local"], label="Local (24)"),
    ]
    ax.legend(
        handles=handles, loc="lower right", bbox_to_anchor=(0.995, 0.08),
        ncol=2, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95,
        columnspacing=0.9, handletextpad=0.35, labelspacing=0.32,
    )


def draw_panel_b(ax: plt.Axes) -> None:
    """Directed sister-breed misidentification flows across 4 regional complexes (no footer box;
    independent TIM, DMA, SAR nodes on both sides of Moroccan band)."""
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 11.4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")

    bands = [
        ("Tibetan Plateau (28/96)",    9.90, 11.20, "#EEF4FB", U.BLUE),
        ("Mongolian steppe (31/96)",   5.75,  9.65, "#FFF8EC", "#B87300"),
        ("Southwest China (9/96)",     4.25,  5.50, "#F3F0FA", U.PURPLE),
        ("Moroccan (12/96)",           0.25,  4.00, "#FDEEEE", U.RED),
    ]
    for btitle, y0, y1, bg, col in bands:
        rect = FancyBboxPatch(
            (0.05, y0), 9.90, y1 - y0,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=bg, edgecolor=col, lw=0.6, alpha=0.68, zorder=0,
        )
        ax.add_patch(rect)
        ax.text(0.22, y1 - 0.14, btitle, ha="left", va="top", fontsize=6.3, fontweight="bold", color=col, zorder=2)

    left_nodes = {
        "OUL":   (0.25, 10.35, "OUL (n = 31)"),
        "WRK":   (0.25,  8.72, "WRK (n = 20)"),
        "MON":   (0.25,  7.82, "MON (n = 14)"),
        "SUT":   (0.25,  6.92, "SUT (n = 24)"),
        "UJM_L": (0.25,  6.12, "UJM (n = 44)"),
        "LSB":   (0.25,  4.68, "LSB (n = 32)"),
        "TIM_L": (0.25,  3.05, "TIM (n = 16)"),
        "DMA_L": (0.25,  1.95, "DMA (n = 29)"),
        "SAR_L": (0.25,  0.85, "SAR (n = 27)"),
    }
    right_nodes = {
        "TIB":   (6.90, 10.35, "TIB (n = 143)"),
        "UJM_R": (6.90,  8.05, "UJM (n = 44)"),
        "SUT_R": (6.90,  6.38, "SUT (n = 24)"),
        "LBB":   (6.90,  4.68, "LBB (n = 95)"),
        "SAR_R": (6.90,  3.05, "SAR (n = 27)"),
        "DMA_R": (6.90,  1.95, "DMA (n = 29)"),
        "TIM_R": (6.90,  0.85, "TIM (n = 16)"),
    }

    box_w, box_h = 2.75, 0.56
    for k, (x0, yc, lbl) in left_nodes.items():
        h = 0.48 if k in ("WRK", "MON", "SUT", "UJM_L") else box_h
        r = FancyBboxPatch((x0, yc - h / 2), box_w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                           facecolor="white", edgecolor="#555555", lw=0.6, zorder=3)
        ax.add_patch(r)
        ax.text(x0 + box_w / 2, yc, lbl, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#222222", zorder=4)

    for k, (x0, yc, lbl) in right_nodes.items():
        r = FancyBboxPatch((x0, yc - box_h / 2), 2.85, box_h, boxstyle="round,pad=0.02,rounding_size=0.10",
                           facecolor="white", edgecolor="#333333", lw=0.7, zorder=3)
        ax.add_patch(r)
        ax.text(x0 + 2.85 / 2, yc, lbl, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#111111", zorder=4)

    # Carefully routed arrows and staggered label positions so ZERO numbers touch crossing arrows
    # Tuple: (src, dst, count, color, lw, rad, lx_frac, ly_offset)
    flows = [
        ("OUL",   "TIB",   28, U.BLUE,    3.3,  0.00, 0.50,  0.24),
        ("WRK",   "UJM_R", 11, "#B86E00", 2.3, -0.05, 0.46,  0.24),
        ("MON",   "UJM_R", 10, "#B86E00", 2.1,  0.00, 0.48,  0.19),
        ("SUT",   "UJM_R",  7, "#B86E00", 1.7,  0.08, 0.24,  0.16),
        ("MON",   "SUT_R",  2, "#D49430", 1.0,  0.18, 0.72, -0.19),
        ("UJM_L", "SUT_R",  1, "#D49430", 0.85, 0.00, 0.48, -0.22),
        ("LSB",   "LBB",    9, U.PURPLE,  2.0,  0.00, 0.50,  0.23),
        # Independent Moroccan flows (total = 5 + 2 + 2 + 1 + 1 + 1 = 12)
        ("TIM_L", "SAR_R",  5, U.RED,     1.8,  0.00, 0.50,  0.24),
        ("TIM_L", "DMA_R",  2, U.CORAL,   1.1,  0.06, 0.23, -0.08),
        ("DMA_L", "SAR_R",  2, U.CORAL,   1.1, -0.06, 0.77, -0.08),
        ("DMA_L", "TIM_R",  1, "#C46B64", 0.85, 0.06, 0.23, -0.10),
        ("SAR_L", "DMA_R",  1, "#C46B64", 0.85,-0.06, 0.77, -0.10),
        ("SAR_L", "TIM_R",  1, "#9E524C", 0.85, 0.00, 0.50, -0.24),
    ]
    for src, dst, cnt, col, lw, rad, tpos, dyl in flows:
        x1, y1 = left_nodes[src][0] + box_w + 0.05, left_nodes[src][1]
        x2, y2 = right_nodes[dst][0] - 0.05, right_nodes[dst][1]
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.2,head_width=2.4",
            color=col, lw=lw, alpha=0.88, zorder=4,
        )
        ax.add_patch(arr)
        xm = x1 + tpos * (x2 - x1)
        ym = y1 + tpos * (y2 - y1) + dyl
        ax.text(
            xm, ym, str(cnt), ha="center", va="center", fontsize=5.8, fontweight="bold", color=col,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88), zorder=6,
        )


def draw_panel_c(ax: plt.Axes, data: dict) -> None:
    dec = data["dec"].sort_values("fst_decile_check").reset_index(drop=True)
    x = np.arange(1, 11)
    e50 = dec["errors_50K"].to_numpy(dtype=int)
    e10 = dec["errors_10K"].to_numpy(dtype=int)
    w = 0.37

    ax.set_axisbelow(True)
    ax.grid(axis="y", color=U.GRID_COLOR, lw=0.5, zorder=0)

    b1 = ax.bar(x - w / 2 - 0.015, e50, width=w, color=U.RED, edgecolor="none", zorder=3,
                label="50K OvR-AFContrast + L2 logistic (96 sheep, 17 pairs)")
    b2 = ax.bar(x + w / 2 + 0.015, e10, width=w, color=U.BLUE, edgecolor="none", zorder=3,
                label="10K OvR-AFContrast + MLP (108 sheep, 25 pairs)")

    for rect, val in zip(b1, e50):
        if val > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, val + 1.4, str(val), ha="center", va="bottom",
                    fontsize=6.0, fontweight="bold", color=U.RED, zorder=5)
    for rect, val in zip(b2, e10):
        if val > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, val + 1.4, str(val), ha="center", va="bottom",
                    fontsize=6.0, fontweight="bold", color=U.BLUE, zorder=5)

    ax.axvspan(0.5, 3.5, color="#F5F6F8", zorder=0)
    ax.text(2.52, 79.0, "D1\u2013D3:\n95/96 (98.96%)", ha="center", va="center", fontsize=5.65, fontweight="bold",
            color="#333333", bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.45, pad=1.5, alpha=0.92), zorder=6)

    ax.set_xlim(0.42, 10.58)
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{i}" for i in x], fontsize=6.8)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_xlabel(r"Pairwise Hudson $F_{\mathrm{ST}}$ decile", fontsize=7.6, labelpad=3.0)
    ax.set_ylabel("Misidentified sheep (n)", fontsize=7.6, labelpad=3.0)

    ax.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.985),
        fontsize=5.9, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95,
    )


def main() -> None:
    U.setup_rcparams()
    data = load_fig3_data()

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 162.0 * U.MM_TO_IN))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[0.96, 1.24], width_ratios=[1.08, 1.00],
        left=0.072, right=0.988, top=0.962, bottom=0.068, hspace=0.28, wspace=0.18,
    )

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_a, data)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c, data)

    U.add_panel_label(fig, ax_a, "A", dx=-0.058, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_b, "B", dx=-0.058, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_c, "C", dx=-0.048, dy=0.010, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. 3 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. 3 text outside canvas: {outside}"

    U.save_figure(fig, "Fig3_misidentification_patterns", dpi=600)
    plt.close(fig)
    print("Fig. 3 final complete!")


if __name__ == "__main__":
    main()
