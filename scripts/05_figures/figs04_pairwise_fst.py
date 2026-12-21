#!/usr/bin/env python3
"""Build SheepID final Fig. S4 (FigS4_pairwise_Hudson_FST.png / .pdf):
  Clean 44x44 blue-scale pairwise Hudson FST heatmap (no numbers inside cells),
  with left and top unified G1-G12 group annotation strips and thin white
  group boundary dividers; colorbar labeled 'Hudson F_ST'; no top title or bottom footnote.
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


def main() -> None:
    U.setup_rcparams()
    bdict = pd.read_csv(U.IN_DIR / "breed_dict_ch2.tsv", sep="\t").sort_values(["display_group_order", "Breed_code"]).reset_index(drop=True)
    fst_raw = pd.read_csv(U.IN_DIR / "fst_44x44.tsv", sep="\t").set_index("breed")

    breeds_raw = list(bdict["Breed"])
    breeds_std = [U.clean_breed_name(b) for b in breeds_raw]
    codes = list(bdict["Breed_code"])
    gids = bdict["display_group_order"].to_numpy(dtype=int)

    mat = fst_raw.loc[breeds_raw, breeds_raw].to_numpy(dtype=float)
    np.fill_diagonal(mat, 0.0)
    vmax = float(np.nanmax(mat))

    # 186 mm x 192 mm (square matrix + clean top/left G1-G12 strips + colorbar + bottom group legend)
    fig = plt.figure(figsize=(186.0 * U.MM_TO_IN, 192.0 * U.MM_TO_IN))
    # Main heatmap axes
    ax = fig.add_axes([0.210, 0.175, 0.680, 0.725])
    ax_top = fig.add_axes([0.210, 0.905, 0.680, 0.032])
    ax_left = fig.add_axes([0.174, 0.175, 0.031, 0.725])
    cax = fig.add_axes([0.905, 0.250, 0.018, 0.560])

    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=vmax, aspect="auto", interpolation="nearest")

    # Crisp thin white dividers between the 12 groups
    grp_spans = []
    i = 0
    while i < 44:
        j = i + 1
        while j < 44 and gids[j] == gids[i]:
            j += 1
        grp_spans.append((int(gids[i]), i, j))
        i = j

    for _, s0, _ in grp_spans[1:]:
        ax.axhline(s0 - 0.5, color="white", lw=0.95, zorder=4)
        ax.axvline(s0 - 0.5, color="white", lw=0.95, zorder=4)

    ax.set_xticks(range(44))
    ax.set_xticklabels(codes, rotation=90, fontsize=5.3)
    ax.set_yticks(range(44))
    ax.set_yticklabels([])
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#333333")
        sp.set_linewidth(0.55)

    # Top G1-G12 strip
    ax_top.set_xlim(-0.5, 43.5)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")
    for g, s0, s1_idx in grp_spans:
        ax_top.add_patch(Rectangle((s0 - 0.5, 0.0), s1_idx - s0, 1.0, facecolor=U.GROUP_COLORS[g], edgecolor="white", lw=0.6))
        ax_top.text(0.5 * (s0 + s1_idx - 1), 0.5, f"G{g}", ha="center", va="center",
                    fontsize=4.9 if g >= 10 else 5.2, fontweight="bold", color=U.GROUP_TEXT_COLORS[g])

    # Left G1-G12 strip + standardized breed names cleanly to its left
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(43.5, -0.5)
    for sp in ax_left.spines.values():
        sp.set_visible(False)
    ax_left.set_xticks([])
    ax_left.set_yticks(range(44))
    ax_left.set_yticklabels([f"{b} ({c})" for b, c in zip(breeds_std, codes)], fontsize=5.15)
    ax_left.tick_params(axis="y", length=0, pad=3.0)
    for g, s0, s1_idx in grp_spans:
        ax_left.add_patch(Rectangle((0.0, s0 - 0.5), 1.0, s1_idx - s0, facecolor=U.GROUP_COLORS[g], edgecolor="white", lw=0.6))
        ax_left.text(0.5, 0.5 * (s0 + s1_idx - 1), f"G{g}", ha="center", va="center",
                     fontsize=4.8 if g >= 10 else 5.1, fontweight="bold", color=U.GROUP_TEXT_COLORS[g])

    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6.2, length=2.2)
    cb.set_label(r"Hudson $F_{\mathrm{ST}}$", fontsize=7.6, labelpad=4.0)

    # Bottom unified 12-group legend
    g_handles = [Patch(facecolor=U.GROUP_COLORS[g], label=U.GROUP_NAMES[g]) for g in range(1, 13)]
    fig.legend(
        handles=g_handles, loc="lower center", bbox_to_anchor=(0.52, 0.012),
        ncol=4, frameon=False, fontsize=5.55, handlelength=1.0, handletextpad=0.30, columnspacing=0.80, labelspacing=0.26,
    )

    outside = U.check_text_bounds(fig)
    print(f"Fig. S4 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S4 text outside canvas: {outside}"

    U.save_figure(fig, "FigS4_pairwise_Hudson_FST", dpi=600)
    plt.close(fig)
    print("Fig. S4 final complete!")


if __name__ == "__main__":
    main()
