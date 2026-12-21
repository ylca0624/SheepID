#!/usr/bin/env python3
"""Build SheepID final Fig. 1 (Fig1_PCA.png / .pdf):
  A: Global PCA (1,289 sheep, 44 breeds) with unified high-contrast 12-group palette
  B-M: 12 zoomed regional/breeding group panels with group color swatch, high-contrast
       discrete per-breed colors, generous top headroom so legends never cover points,
       and standardized breed names.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import common as U


def load_fig1_data() -> tuple[pd.DataFrame, float, float]:
    pca = pd.read_csv(U.IN_DIR / "pca_1289.tsv.gz", sep="\t")
    pvar = pd.read_csv(U.IN_DIR / "pca_var.tsv", sep="\t")
    bdict = pd.read_csv(U.IN_DIR / "breed_dict_ch2.tsv", sep="\t")

    b2g = dict(zip(bdict["Breed"], bdict["display_group_order"].astype(int)))
    b2c = dict(zip(bdict["Breed"], bdict["Breed_code"].astype(str)))
    pca["Group_id"] = pca["Breed"].map(b2g).astype(int)
    pca["Code"] = pca["Breed"].map(b2c).astype(str)
    pca["Breed_std"] = pca["Breed"].map(U.clean_breed_name)

    pc1_pct = float(pvar.loc[pvar["PC"] == 1, "explained_variance_percent"].iloc[0])
    pc2_pct = float(pvar.loc[pvar["PC"] == 2, "explained_variance_percent"].iloc[0])
    assert len(pca) == 1289 and pca["Breed_std"].nunique() == 44
    return pca, pc1_pct, pc2_pct


def draw_global_panel(ax: plt.Axes, pca: pd.DataFrame, pc1_pct: float, pc2_pct: float) -> None:
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="#D8D8D8", lw=0.55, zorder=0)
    ax.axvline(0.0, color="#D8D8D8", lw=0.55, zorder=0)
    ax.grid(True, color="#F2F2F2", lw=0.45, zorder=0)

    handles = []
    for g in range(1, 13):
        sub = pca[pca["Group_id"] == g]
        col = U.GROUP_COLORS[g]
        mk = U.GROUP_MARKERS[g]
        sz = 20 if mk != "*" else 34
        ax.scatter(
            sub["PC1"], sub["PC2"], s=sz, c=col, marker=mk,
            edgecolors="white", linewidths=0.28, alpha=0.88, zorder=3 + (0.05 * g),
        )
        handles.append(
            Line2D(
                [0], [0], marker=mk, ls="none", color="none",
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.3,
                markersize=5.4 if mk != "*" else 7.2, label=U.GROUP_NAMES[g],
            )
        )

    xmin, xmax = float(pca["PC1"].min()), float(pca["PC1"].max())
    ymin, ymax = float(pca["PC2"].min()), float(pca["PC2"].max())
    dx = xmax - xmin
    dy = ymax - ymin
    ax.set_xlim(xmin - 0.06 * dx, xmax + 0.08 * dx)
    # Extra top clearance for clean 2-column legend in upper-right empty space (PC1 > -0.015, PC2 > 0.055)
    ax.set_ylim(ymin - 0.06 * dy, ymax + 0.14 * dy)

    ax.set_xlabel(f"PC1 ({pc1_pct:.2f}%)", fontsize=7.6, labelpad=2.5)
    ax.set_ylabel(f"PC2 ({pc2_pct:.2f}%)", fontsize=7.6, labelpad=2.5)
    ax.tick_params(labelsize=6.6)

    ax.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.995),
        ncol=2, fontsize=5.65, frameon=True, facecolor="white", edgecolor="#DCDCDC",
        framealpha=0.95, handletextpad=0.25, columnspacing=0.65, labelspacing=0.28, borderpad=0.35,
    )


def draw_group_zoom(ax: plt.Axes, pca: pd.DataFrame, g: int) -> None:
    sub = pca[pca["Group_id"] == g].copy()
    bg = pca[pca["Group_id"] != g]
    breeds = sorted(sub["Breed_std"].unique())
    n_b = len(breeds)

    xmin, xmax = float(sub["PC1"].min()), float(sub["PC1"].max())
    ymin, ymax = float(sub["PC2"].min()), float(sub["PC2"].max())
    dx = max(xmax - xmin, 0.004)
    dy = max(ymax - ymin, 0.0025)

    # Dynamic legend headroom based on number of legend rows so legend NEVER overlaps points
    ncol = 2 if n_b >= 4 else 1
    n_rows = int(np.ceil(n_b / ncol))
    top_pad_frac = 0.22 + 0.145 * n_rows
    if g == 1:
        top_pad_frac = 0.22 + 0.155 * n_rows  # 11 breeds -> 6 rows, generous safety band
    elif g in (4, 8):
        top_pad_frac = 0.24 + 0.155 * n_rows

    xlo, xhi = xmin - 0.10 * dx, xmax + 0.10 * dx
    ylo, yhi = ymin - 0.12 * dy, ymax + top_pad_frac * dy

    ax.set_axisbelow(True)
    ax.axhline(0.0, color="#E4E4E4", lw=0.45, zorder=0)
    ax.axvline(0.0, color="#E4E4E4", lw=0.45, zorder=0)

    # Subtle background sheep inside viewport
    bg_in = bg[(bg["PC1"] >= xlo) & (bg["PC1"] <= xhi) & (bg["PC2"] >= ylo) & (bg["PC2"] <= yhi)]
    if len(bg_in) > 0:
        ax.scatter(bg_in["PC1"], bg_in["PC2"], s=5.5, c="#DCDFE4", marker="o", edgecolors="none", alpha=0.50, zorder=1)

    handles = []
    for i, bname in enumerate(breeds):
        sb = sub[sub["Breed_std"] == bname]
        col = U.BREED_DISCRETE_PALETTE[i % len(U.BREED_DISCRETE_PALETTE)]
        mk = U.BREED_DISCRETE_MARKERS[i % len(U.BREED_DISCRETE_MARKERS)]
        sz = 16 if mk != "*" else 26
        ax.scatter(
            sb["PC1"], sb["PC2"], s=sz, c=col, marker=mk,
            edgecolors="white", linewidths=0.25, alpha=0.90, zorder=3 + 0.02 * i,
        )
        handles.append(
            Line2D(
                [0], [0], marker=mk, ls="none", color="none",
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.25,
                markersize=4.2 if mk != "*" else 5.6, label=bname,
            )
        )

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.locator_params(axis="x", nbins=4)
    ax.locator_params(axis="y", nbins=4)
    ax.tick_params(labelsize=5.4, length=2.0, pad=1.6)
    ax.set_xlabel("PC1", fontsize=6.1, labelpad=1.5)
    ax.set_ylabel("PC2", fontsize=6.1, labelpad=1.5)

    # Colored group swatch anchored to top-left of panel title
    ax.add_patch(
        Rectangle(
            (0.0, 1.032), 0.055, 0.055,
            transform=ax.transAxes, facecolor=U.GROUP_COLORS[g],
            edgecolor="#333333", lw=0.4, clip_on=False, zorder=8,
        )
    )
    ax.text(
        0.075, 1.030, U.GROUP_NAMES[g],
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=6.4, fontweight="bold", color="#111111", clip_on=False,
    )

    fs_leg = 4.65 if n_b >= 6 else (5.05 if n_b >= 4 else 5.35)
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.992),
        ncol=ncol, fontsize=fs_leg, frameon=True, facecolor="white", edgecolor="#E0E0E0",
        framealpha=0.94, handletextpad=0.20, columnspacing=0.45, labelspacing=0.18, borderpad=0.24,
    )


def main() -> None:
    U.setup_rcparams()
    pca, pc1_pct, pc2_pct = load_fig1_data()

    # 210 mm x 214 mm square-balanced 4x4 grid (Panel A spans [0:2, 0:2]; B-M fill remaining 12 cells)
    fig = plt.figure(figsize=(210.0 * U.MM_TO_IN, 214.0 * U.MM_TO_IN))
    gs = fig.add_gridspec(
        4, 4,
        left=0.062, right=0.982, top=0.956, bottom=0.044,
        wspace=0.35, hspace=0.40,
    )

    ax_a = fig.add_subplot(gs[0:2, 0:2])
    draw_global_panel(ax_a, pca, pc1_pct, pc2_pct)
    U.add_panel_label(fig, ax_a, "A", dx=-0.050, dy=0.012, fontsize=11.0)

    zoom_slots = [
        (1,  (0, 2), "B"),
        (2,  (0, 3), "C"),
        (3,  (1, 2), "D"),
        (4,  (1, 3), "E"),
        (5,  (2, 0), "F"),
        (6,  (2, 1), "G"),
        (7,  (2, 2), "H"),
        (8,  (2, 3), "I"),
        (9,  (3, 0), "J"),
        (10, (3, 1), "K"),
        (11, (3, 2), "L"),
        (12, (3, 3), "M"),
    ]
    for g, (r, c), letter in zoom_slots:
        ax = fig.add_subplot(gs[r, c])
        draw_group_zoom(ax, pca, g)
        U.add_panel_label(fig, ax, letter, dx=-0.044, dy=0.012, fontsize=9.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. 1 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. 1 text outside canvas: {outside}"

    U.save_figure(fig, "Fig1_PCA", dpi=600)
    plt.close(fig)
    print("Fig. 1 final complete!")


if __name__ == "__main__":
    main()
