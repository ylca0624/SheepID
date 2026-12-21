#!/usr/bin/env python3
"""Build SheepID final Fig. S8 (FigS8_additional_EHH_and_haplotype_networks.png / .pdf):
  A: D'man B4GALNT2-IGF2BP1 standard selscan --ehh decay curve (29.4 vs 3.7 kb, 8.05x)
  B: D'man RXFP2 standard selscan --ehh decay curve (119.1 vs 20.1 kb, 5.93x)
  C: Tan DIO2-TSHR whole-autosome 25-SNP MST network (24/25 target-enriched haplotypes in Tan; H06 n = 19)
  D: Chahar PPARGC1A whole-autosome 25-SNP MST network (4/5 Chahar target-enriched copies within 2 SNPs of SAM H10)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Wedge
import numpy as np
import pandas as pd

import common as U


def draw_ehh_panel(ax: plt.Axes, curves: pd.DataFrame, sm: pd.DataFrame,
                   locus: str, group: str, role: str, title: str,
                   te_col: str, alt_col: str, expect_te: float, expect_alt: float) -> None:
    csub = curves[(curves["locus"] == locus) & (curves["group"] == group) &
                  (curves["role"] == role) & (curves["subset"] == "target")].sort_values("offset_kb")
    srow = sm[(sm["locus"] == locus) & (sm["group"] == group) &
              (sm["role"] == role) & (sm["subset"] == "target")].iloc[0]

    te_kb = float(srow["iHH_cutoff005_target_enriched_kb"])
    alt_kb = float(srow["iHH_cutoff005_alternative_kb"])
    ratio = float(srow["iHH_cutoff005_ratio"])
    n_te = int(srow["subset_n_hap_target_enriched"])
    n_alt = int(srow["subset_n_hap_alternative"])

    assert abs(te_kb - expect_te) < 0.25, f"{locus}: expected {expect_te}, got {te_kb}"
    assert abs(alt_kb - expect_alt) < 0.25, f"{locus}: expected {expect_alt}, got {alt_kb}"

    x = csub["offset_kb"].to_numpy(dtype=float)
    y_te = csub["EHH_target_enriched"].to_numpy(dtype=float)
    y_alt = csub["EHH_alternative"].to_numpy(dtype=float)

    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.75, zorder=1)
    ax.axhline(0.05, color="#CCCCCC", ls="--", lw=0.65, zorder=1)

    ax.fill_between(x, 0, y_te, color=te_col, alpha=0.14, lw=0, zorder=2)
    ax.plot(x, y_te, color=te_col, ls="-", lw=1.45, zorder=4,
            label=f"Target-enriched ({n_te}/{n_te + n_alt}): iHH = {te_kb:.1f} kb")
    ax.plot(x, y_alt, color=alt_col, ls=":", lw=1.35, zorder=3,
            label=f"Alternative ({n_alt}/{n_te + n_alt}): iHH = {alt_kb:.1f} kb")

    ax.set_xlim(-305, 305)
    ax.set_ylim(-0.03, 1.24)
    ax.set_xticks([-300, -200, -100, 0, 100, 200, 300])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.tick_params(labelsize=6.1)
    ax.set_xlabel("Distance from lead SNP (kb)", fontsize=6.6, labelpad=2.0)
    ax.set_ylabel("EHH in D'man sheep", fontsize=6.6, labelpad=2.0)
    ax.set_title(title, fontsize=6.9, fontweight="bold", loc="left", pad=4.0)

    ax.text(0.03, 0.88, f"iHH ratio = {ratio:.2f}\u00d7", transform=ax.transAxes,
            ha="left", va="top", fontsize=5.8, fontweight="bold", color=te_col,
            bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, pad=1.4, alpha=0.92), zorder=6)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.98), frameon=True, facecolor="white",
              edgecolor="#DDDDDD", fontsize=5.35, handlelength=1.4, handletextpad=0.35, borderpad=0.28)


def plot_mst_panel(ax: plt.Axes, hap_df: pd.DataFrame, locus_code: str,
                   breed_colors: dict[str, str], title: str,
                   callouts: list[tuple[str, tuple[float, float], str, str, str]],
                   seed: int = 42, legend_handles: list | None = None,
                   legend_loc: str = "lower right", legend_ncol: int = 2) -> None:
    nodes = hap_df[(hap_df["locus_code"] == locus_code) & (hap_df["section"] == "haplotype_nodes")].copy()
    edges = hap_df[(hap_df["locus_code"] == locus_code) & (hap_df["section"] == "mst_edges")].copy()

    adj: dict[str, list[tuple[str, float]]] = {nid: [] for nid in nodes["node_or_site_id"]}
    for r in edges.itertuples(index=False):
        u, v, d = str(r.node_or_site_id), str(r.target_node_id), max(float(r.pos_or_hamming_dist), 1.0)
        if u in adj and v in adj:
            adj[u].append((v, d))
            adj[v].append((u, d))

    rng = np.random.default_rng(seed)
    n_ids = list(nodes["node_or_site_id"])
    te_map = dict(zip(nodes["node_or_site_id"], nodes["carries_target_lead_allele"].astype(int)))
    cnt_map = dict(zip(nodes["node_or_site_id"], nodes["hap_count_total"].astype(int)))
    comp_map = dict(zip(nodes["node_or_site_id"], nodes["breed_composition"].astype(str)))

    te_hub = nodes[nodes["carries_target_lead_allele"] == 1].sort_values("hap_count_total", ascending=False).iloc[0]["node_or_site_id"]
    alt_hub = nodes[nodes["carries_target_lead_allele"] == 0].sort_values("hap_count_total", ascending=False).iloc[0]["node_or_site_id"]

    pos = {}
    for nid in n_ids:
        if nid == alt_hub:
            pos[nid] = np.array([-1.45, 0.0])
        elif nid == te_hub:
            pos[nid] = np.array([1.45, 0.0])
        else:
            x0 = 1.35 + rng.uniform(-0.70, 0.85) if te_map[nid] == 1 else -1.10 + rng.uniform(-0.85, 0.95)
            pos[nid] = np.array([x0, rng.uniform(-1.05, 1.05)])

    for _ in range(200):
        forces = {nid: np.zeros(2) for nid in n_ids}
        for u in n_ids:
            for v, w in adj[u]:
                dvec = pos[v] - pos[u]
                dist = max(float(np.hypot(dvec[0], dvec[1])), 1e-4)
                target = 0.29 + 0.036 * min(w, 12.0)
                forces[u] += 0.08 * (dist - target) * (dvec / dist)
        for i in range(len(n_ids)):
            for j in range(i + 1, len(n_ids)):
                u, v = n_ids[i], n_ids[j]
                dvec = pos[u] - pos[v]
                dist = max(float(np.hypot(dvec[0], dvec[1])), 0.05)
                if dist < 0.78:
                    f = 0.019 / (dist * dist)
                    forces[u] += f * (dvec / dist)
                    forces[v] -= f * (dvec / dist)
        for nid in n_ids:
            if nid in (alt_hub, te_hub):
                continue
            pos[nid] += np.clip(forces[nid], -0.15, 0.15)
            pos[nid][0] += 0.02 * (1.30 if te_map[nid] == 1 else -1.15 - pos[nid][0]) * 0.25

    radii = {nid: 0.068 + 0.026 * np.sqrt(cnt_map[nid]) for nid in n_ids}
    pos = U.relax_mst_positions(pos, radii, min_gap=0.062, iters=450)

    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    ax.set_aspect("equal")
    ax.set_xlim(xs.min() - 0.65, xs.max() + 0.65)
    ax.set_ylim(ys.min() - 0.62, ys.max() + 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#D5D5D5")
        sp.set_linewidth(0.55)

    for r in edges.itertuples(index=False):
        u, v = str(r.node_or_site_id), str(r.target_node_id)
        if u in pos and v in pos:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#B5B5B5", lw=0.68, zorder=1)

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
        ax.add_patch(plt.Circle((cx, cy), rad, facecolor="none", edgecolor=ec, lw=1.2 if te_map[nid] == 1 else 0.5, zorder=4))

    for target_suffix, rel_xy, txt, col, ha in callouts:
        match = [nid for nid in n_ids if nid.endswith(target_suffix)]
        assert len(match) == 1, f"{locus_code}: {target_suffix} -> {match}"
        nid = match[0]
        cx, cy = pos[nid]
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        tx = xlim[0] + rel_xy[0] * (xlim[1] - xlim[0])
        ty = ylim[0] + rel_xy[1] * (ylim[1] - ylim[0])
        ax.annotate(
            txt, xy=(cx, cy), xytext=(tx, ty), ha=ha, va="center",
            fontsize=5.2, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.70, shrinkA=1.5, shrinkB=radii[nid] * 17),
            bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.42, pad=1.2, alpha=0.94), zorder=8,
        )

    if legend_handles:
        ax.legend(handles=legend_handles, loc=legend_loc, bbox_to_anchor=(0.99, 0.01) if "right" in legend_loc else (0.01, 0.01),
                  ncol=legend_ncol, fontsize=5.0, frameon=True, facecolor="white", edgecolor="#DDDDDD",
                  handletextpad=0.3, columnspacing=0.6, borderpad=0.24)
    ax.set_title(title, fontsize=6.9, fontweight="bold", loc="left", pad=4.0)


def main() -> None:
    U.setup_rcparams()
    curves = pd.read_csv(U.IN_DIR / "v09_ehh_curves.tsv.gz", sep="\t")
    sm = pd.read_csv(U.IN_DIR / "v09_ehh_summary.tsv", sep="\t")
    hap_dio2 = pd.read_csv(U.IN_DIR / "v09_hap25_dir/13_DIO2_TSHR_hap25_network.tsv", sep="\t")
    hap_ppar = pd.read_csv(U.IN_DIR / "v09_hap25_dir/11_PPARGC1A_hap25_network.tsv", sep="\t")

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 168.0 * U.MM_TO_IN))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.88, 1.12], left=0.085, right=0.980, top=0.955, bottom=0.045, wspace=0.22, hspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_ehh_panel(
        ax_a, curves, sm,
        locus="03_B4GALNT2", group="04_Dman_vs_Sardi", role="lead_OMIA440",
        title="D'man " + U.fmt_gene("B4GALNT2\u2013IGF2BP1") + " (" + U.fmt_gene("FecL") + ") EHH",
        te_col=U.RED, alt_col=U.BLUE, expect_te=29.39, expect_alt=3.65,
    )
    draw_ehh_panel(
        ax_b, curves, sm,
        locus="10_RXFP2", group="05_Dman_vs_Timahdite", role="lead",
        title="D'man " + U.fmt_gene("RXFP2") + " EHH",
        te_col=U.PURPLE, alt_col=U.BLUE, expect_te=119.06, expect_alt=20.08,
    )

    # Panel C: Tan DIO2-TSHR 25-SNP MST network (24/25 target-enriched haplotypes in Tan)
    bcols_dio2 = {
        "Tan": U.RED, "Hu": U.BLUE, "Ujimqin": U.LIGHTBLUE,
        "Small Tail Han": "#95B2D6", "Sunit": "#B5CBE3",
        "Large Tailed Han": "#C4D6EA", "Wu Ranke": "#7A98BC", "Mongolian": "#5E80A8",
    }
    leg_c = [
        Patch(facecolor=U.RED, label="Tan (30)"),
        Patch(facecolor=U.BLUE, label="Other 7 Mongolian (326)"),
    ]
    plot_mst_panel(
        ax_c, hap_dio2, "13_DIO2_TSHR", bcols_dio2,
        title=U.fmt_gene("DIO2\u2013TSHR") + " 25-SNP network (Tan incomplete sweep)",
        callouts=[
            ("_H06", (0.97, 0.92), "Tan hub H06 (n = 19: 18 Tan, 1 UJM)\n24/25 target-enriched copies in Tan", U.RED, "right"),
            ("_H01", (0.03, 0.11), "Alternative H01 (n = 101)", U.BLUE, "left"),
        ],
        seed=51, legend_handles=leg_c, legend_loc="lower right", legend_ncol=1,
    )

    # Panel D: Chahar PPARGC1A 25-SNP MST network (4/5 Chahar target-enriched copies within 2 SNPs of SAM H10)
    bcols_ppar = {
        "South African Mutton Merino": U.RED,
        "Chahar": U.GOLD,
        "Northeast Fine-wool": U.PURPLE,
        "Chinese Merino": "#008B8B",
        "Hu": U.BLUE, "Tan": U.LIGHTBLUE, "Ujimqin": "#95B2D6",
        "Sunit": "#B5CBE3", "Mongolian": "#C4D6EA",
    }
    leg_d = [
        Patch(facecolor=U.RED, label="SAM"),
        Patch(facecolor=U.GOLD, label="CHA"),
        Patch(facecolor=U.PURPLE, label="NFW"),
        Patch(facecolor="#008B8B", label="CHM"),
        Patch(facecolor=U.BLUE, label="Mongolian"),
    ]
    plot_mst_panel(
        ax_d, hap_ppar, "11_PPARGC1A", bcols_ppar,
        title=U.fmt_gene("PPARGC1A") + " 25-SNP network (SAM \u2192 CHA introgression)",
        callouts=[
            ("_H10", (0.97, 0.92), "SAM core H10 (n = 13: 10 SAM, 1 CHA, 1 NFW, 1 Hu)\n4/5 CHA target-enriched \u2264 2 SNPs", U.RED, "right"),
            ("_H01", (0.03, 0.11), "Alternative H01 (n = 127)", U.BLUE, "left"),
        ],
        seed=89, legend_handles=leg_d, legend_loc="lower right", legend_ncol=3,
    )

    U.add_panel_label(fig, ax_a, "A", dx=-0.068, dy=0.012, fontsize=10.5)
    U.add_panel_label(fig, ax_b, "B", dx=-0.052, dy=0.012, fontsize=10.5)
    fig.canvas.draw()
    pos_c = ax_c.get_position()
    pos_d = ax_d.get_position()
    y_cd = max(pos_c.y1, pos_d.y1) + 0.022
    fig.text(pos_c.x0 - 0.068, y_cd, "C", fontsize=10.5, fontweight="bold", fontfamily="Arial", color=U.DARKGREY, ha="left", va="bottom")
    fig.text(pos_d.x0 - 0.052, y_cd, "D", fontsize=10.5, fontweight="bold", fontfamily="Arial", color=U.DARKGREY, ha="left", va="bottom")

    outside = U.check_text_bounds(fig)
    print(f"Fig. S8 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. S8 text outside canvas: {outside}"

    U.save_figure(fig, "FigS8_additional_EHH_and_haplotype_networks", dpi=600)
    plt.close(fig)
    print("Fig. S8 final complete!")


if __name__ == "__main__":
    main()
