#!/usr/bin/env python3
"""Build SheepID final Fig. S7 (FigS7_phased_haplotype_mosaics.png / .pdf):
  6-locus 25-SNP whole-autosome phased haplotype brick mosaics from Beagle v5.5.
  Lossless equal-height breed strips via pcolormesh polarized to each locus's dominant
  target-enriched haplotype (Panel B updated to EXT2-ALX4 H06).
"""
from __future__ import annotations

from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

import common as U


BRICK_RED = "#D53022"
BRICK_BLUE = "#D7E6F5"
GOLD = "#FDA400"

PANEL_SPECS = [
    (
        "A", "01_TBXT", "Chr 8",
        U.fmt_gene("TBXT") + " core haplotypes (shared fat-rumped H02)",
        ["DUL", "KAZ", "ALT", "BSB", "SUT", "UJM", "WRK", "MON", "TAN", "LTH", "STH", "HUS"],
        "01_TBXT_H02",
    ),
    (
        "B", "07_EXT2_ALX4", "Chr 15",
        U.fmt_gene("EXT2\u2013ALX4") + " core haplotypes (Tan-specific H06)",
        ["TAN", "LTH", "STH", "SUT", "UJM", "WRK", "MON", "HUS"],
        "07_EXT2_ALX4_H06",
    ),
    (
        "C", "13_DIO2_TSHR", "Chr 7",
        U.fmt_gene("DIO2\u2013TSHR") + " core haplotypes (Tan incomplete sweep)",
        ["TAN", "LTH", "STH", "SUT", "UJM", "WRK", "MON", "HUS"],
        "13_DIO2_TSHR_H06",
    ),
    (
        "D", "03_B4GALNT2", "Chr 11",
        U.fmt_gene("B4GALNT2\u2013IGF2BP1") + " (" + U.fmt_gene("FecL") + ") haplotypes (DMA\u2013LAC H01)",
        ["DMA", "LAC", "SAR", "TIM"],
        "03_B4GALNT2_H01",
    ),
    (
        "E", "08_FGF7_FBN1", "Chr 7",
        U.fmt_gene("FGF7\u2013FBN1") + " haplotypes (DME retains COO/ROM)",
        ["EFR", "DME", "COO", "ROM"],
        "08_FGF7_FBN1_H05",
    ),
    (
        "F", "11_PPARGC1A", "Chr 6",
        U.fmt_gene("PPARGC1A") + " haplotypes (SAM \u2192 CHA introgression)",
        ["SAM", "CHA", "NFW", "CHM", "UJM", "SUT", "MON", "TAN", "HUS"],
        "11_PPARGC1A_H10",
    ),
]


def extract_locus_bricks(locus_code: str, breed_codes: list[str], code2clean: dict[str, str], expected_hub: str) -> dict:
    df = pd.read_csv(U.IN_DIR / f"v09_hap25_dir/{locus_code}_hap25_network.tsv", sep="\t", low_memory=False)
    sites = df[(df["locus_code"] == locus_code) & (df["section"] == "snp_sites")].reset_index(drop=True)
    nodes = df[(df["locus_code"] == locus_code) & (df["section"] == "haplotype_nodes")].reset_index(drop=True)

    n_sites = len(sites)
    assert n_sites == 25, f"{locus_code}: expected 25 sites, got {n_sites}"
    lead_cols = sites.index[sites["carries_target_lead_allele"] == 1].tolist()
    assert len(lead_cols) == 1, f"{locus_code}: lead_cols={lead_cols}"
    lead_col = int(lead_cols[0])
    pos_mb = sites["pos_or_hamming_dist"].to_numpy(dtype=float) / 1e6

    hub_row = nodes[nodes["carries_target_lead_allele"] == 1].sort_values("hap_count_total", ascending=False).iloc[0]
    hub_id = str(hub_row["node_or_site_id"])
    assert hub_id == expected_hub, f"{locus_code}: expected hub {expected_hub}, got {hub_id}"
    hub_seq = str(hub_row["haplotype_seq"])
    assert len(hub_seq) == n_sites

    breed_haps: dict[str, list[tuple[int, int, np.ndarray]]] = defaultdict(list)
    for r in nodes.itertuples(index=False):
        seq = str(r.haplotype_seq)
        pol = np.array([1 if ch == hch else 0 for ch, hch in zip(seq, hub_seq)], dtype=np.int8)
        is_te = int(r.carries_target_lead_allele)
        n_match = int(pol.sum())
        for bname, cnt in U.parse_breed_comp(str(r.breed_composition)).items():
            for _ in range(cnt):
                breed_haps[bname].append((is_te, n_match, pol))

    ordered_mats = []
    for code in breed_codes:
        bclean = code2clean[code]
        items = breed_haps.get(bclean, [])
        assert len(items) > 0, f"{locus_code}: zero haplotypes for {code} ({bclean})"
        items.sort(key=lambda t: (-t[0], -t[1]))
        mat = np.vstack([t[2] for t in items])
        ordered_mats.append((code, len(items), mat))

    return {
        "n_sites": n_sites,
        "lead_col": lead_col,
        "pos_min_mb": float(pos_mb.min()),
        "pos_max_mb": float(pos_mb.max()),
        "hub_id": hub_id,
        "breed_mats": ordered_mats,
    }


def draw_haplotype_brick_panel(ax: plt.Axes, info: dict, chrom_lbl: str, title: str) -> None:
    breed_mats = info["breed_mats"]
    n_breeds = len(breed_mats)
    n_sites = info["n_sites"]
    lead_col = info["lead_col"]
    cmap = ListedColormap([BRICK_BLUE, BRICK_RED])
    x_edges = np.arange(n_sites + 1, dtype=float)

    y_centers, y_labels = [], []
    for idx_b, (code, k_b, mat) in enumerate(breed_mats):
        y_top = float(n_breeds - idx_b)
        y_bot = float(n_breeds - idx_b - 1)
        mat_plot = mat[::-1, :]
        y_edges = np.linspace(y_bot, y_top, k_b + 1)
        ax.pcolormesh(x_edges, y_edges, mat_plot, cmap=cmap, vmin=0, vmax=1,
                      shading="flat", edgecolor="none", rasterized=False, zorder=2)
        y_centers.append(0.5 * (y_bot + y_top))
        y_labels.append(f"{code} ({k_b})")

    for x_c in range(1, n_sites):
        ax.axvline(float(x_c), color="white", lw=0.28, alpha=0.85, zorder=3)
    for b_i in range(1, n_breeds):
        ax.axhline(float(b_i), color="#222222", lw=0.72, zorder=4)

    ax.add_patch(Rectangle((float(lead_col), 0.0), 1.0, float(n_breeds),
                           facecolor="none", edgecolor=GOLD, lw=1.25, zorder=6))
    ax.scatter([lead_col + 0.5], [n_breeds * 1.034], marker="v", s=24,
               color=GOLD, edgecolor="#8C5400", linewidths=0.45, clip_on=False, zorder=8)

    ax.set_xlim(0.0, float(n_sites))
    ax.set_ylim(0.0, float(n_breeds))
    ax.set_yticks(y_centers)
    ax.set_yticklabels(y_labels, fontsize=5.35)
    ax.tick_params(axis="y", length=0, pad=2.4)

    ax.set_xticks([0.5, 4.5, 9.5, 14.5, 19.5, 24.5])
    ax.set_xticklabels(["1", "5", "10", "15", "20", "25"], fontsize=5.55)
    ax.tick_params(axis="x", length=2.0, pad=1.8)
    ax.set_xlabel(f"25 core SNPs ({chrom_lbl}: {info['pos_min_mb']:.3f}\u2013{info['pos_max_mb']:.3f} Mb)",
                  fontsize=5.85, labelpad=2.0)
    ax.set_title(title, fontsize=6.45, fontweight="bold", loc="left", pad=11.5)

    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#222222")
        ax.spines[sp].set_linewidth(0.6)


def main() -> None:
    U.setup_rcparams()
    bdict = pd.read_csv(U.TBL_DIR / "Table_S2.tsv", sep="\t")
    code2clean = dict(zip(bdict["Code"], bdict["Breed"]))

    infos = {}
    for letter, loc, _, _, codes, expected_hub in PANEL_SPECS:
        infos[letter] = extract_locus_bricks(loc, codes, code2clean, expected_hub)

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 228.0 * U.MM_TO_IN), facecolor="white")
    coords = {
        "A": [0.100, 0.674, 0.382, 0.244],
        "B": [0.596, 0.674, 0.382, 0.244],
        "C": [0.100, 0.356, 0.382, 0.244],
        "D": [0.596, 0.356, 0.382, 0.244],
        "E": [0.100, 0.042, 0.382, 0.244],
        "F": [0.596, 0.042, 0.382, 0.244],
    }
    lbl_pos = {
        "A": (0.012, 0.952), "B": (0.508, 0.952),
        "C": (0.012, 0.634), "D": (0.508, 0.634),
        "E": (0.012, 0.320), "F": (0.508, 0.320),
    }

    for letter, loc, chr_lbl, title, _, _ in PANEL_SPECS:
        ax = fig.add_axes(coords[letter])
        draw_haplotype_brick_panel(ax, infos[letter], chr_lbl, title)
        lx, ly = lbl_pos[letter]
        fig.text(lx, ly, letter, fontsize=10.2, fontweight="bold", fontfamily="Arial", color=U.DARKGREY, ha="left", va="top")

    leg_handles = [
        Patch(facecolor=BRICK_RED, edgecolor="#888888", lw=0.4, label="Target-enriched haplotype allele"),
        Patch(facecolor=BRICK_BLUE, edgecolor="#888888", lw=0.4, label="Alternative haplotype allele"),
        Line2D([0], [0], marker="v", ls="none", mfc=GOLD, mec="#8C5400", mew=0.45, ms=5.5, label="Lead SNP"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=3, fontsize=6.1, handlelength=1.15, handletextpad=0.4, columnspacing=1.5, frameon=False,
    )

    outside = U.check_text_bounds(fig)
    print(f"Fig. S7 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S7 text outside canvas: {outside}"

    U.save_figure(fig, "FigS7_phased_haplotype_mosaics", dpi=600)
    plt.close(fig)
    print("Fig. S7 final complete!")


if __name__ == "__main__":
    main()
