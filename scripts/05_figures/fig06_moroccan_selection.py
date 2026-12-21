#!/usr/bin/env python3
"""Build SheepID final Fig. 6 (Fig6_moroccan_selection_signatures.png / .pdf; strictly v09 selscan + Beagle 5.5):
  A: Five local sliding-window FST tracks (old z values removed -> Fig. S6)
  B: Whole-autosome B4GALNT2-IGF2BP1 / FecL 25-SNP MST network (H01 n=30: D'man 27 | Sardi 2 | Lacaune 1;
     Alternative core H02 n=12; NO bottom grey strip, NO Circum-Mediterranean)
  C: Timahdite three co-selected pigmentation sweeps (standard selscan --ehh; NO old z, NO p.S436N)
  D: 6-SNP target-enriched allele dosage barcode across 102 sheep (Timahdite spelled out; italic gene labels)
  E: 2D orthogonal module SHAP (clean axes: SHAP toward D'man / SHAP toward Timahdite)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Wedge
import numpy as np
import pandas as pd

import common as U


def load_fig6_data() -> dict:
    return {
        "tr_ehh": pd.read_csv(U.IN_DIR / "fig6_local_tracks.tsv", sep="\t", low_memory=False),
        "ehh_curves": pd.read_csv(U.IN_DIR / "v09_ehh_curves.tsv.gz", sep="\t"),
        "ehh_sum": pd.read_csv(U.IN_DIR / "v09_ehh_summary.tsv", sep="\t"),
        "hap": pd.read_csv(U.IN_DIR / "v09_hap25_dir/03_B4GALNT2_hap25_network.tsv", sep="\t"),
        "orth": pd.read_csv(U.IN_DIR / "fig6_orth_shap.tsv", sep="\t"),
    }


def draw_panel_a(axes5: list[plt.Axes], data: dict) -> None:
    df = data["tr_ehh"]
    spec = [
        ("03_B4GALNT2", "DMA_vs_SAR", U.RED,  U.fmt_gene("B4GALNT2\u2013IGF2BP1") + r" (DMA vs SAR: $F_{\mathrm{ST}} = 0.1656$)", 0.25),
        ("10_RXFP2",    "DMA_vs_TIM", U.RED,  U.fmt_gene("RXFP2") + r" (DMA vs TIM: $F_{\mathrm{ST}} = 0.4989$)", 0.62),
        ("02_SLC45A2",  "TIM_vs_SAR", U.BLUE, U.fmt_gene("SLC45A2") + r" (TIM vs SAR: $F_{\mathrm{ST}} = 0.0727$)", 0.12),
        ("06_EDN3",     "TIM_vs_SAR", U.BLUE, U.fmt_gene("EDN3") + r" (TIM vs SAR: $F_{\mathrm{ST}} = 0.2677$, $\ln\pi = 4.16$)", 0.36),
        ("09_BNC2",     "TIM_vs_DMA", U.BLUE, U.fmt_gene("BNC2") + r" (TIM vs DMA: $F_{\mathrm{ST}} = 0.3192$)", 0.42),
    ]
    for idx, (ax, (loc, comp, col, ttl, ymax)) in enumerate(zip(axes5, spec)):
        sub = df[(df["record_type"] == "LOCAL_TRACK") & (df["locus_code"] == loc) & (df["comparison"] == comp)].sort_values("offset_from_lead_kb")
        sub = sub[sub["offset_from_lead_kb"].abs() <= 350]
        x = sub["offset_from_lead_kb"].to_numpy(dtype=float)
        y = np.maximum(sub["hudson_FST"].to_numpy(dtype=float), 0.0)

        ax.set_axisbelow(True)
        ax.grid(axis="x", color=U.GRID_COLOR, lw=0.4, zorder=0)
        ax.axvline(0.0, color="#888888", ls=":", lw=0.65, zorder=1)
        ax.axhline(0.0038, color="#555555", ls="--", lw=0.55, zorder=2)
        ax.fill_between(x, 0, y, color=col, alpha=0.22, lw=0, zorder=3)
        ax.plot(x, y, color=col, lw=1.0, zorder=4)
        ax.set_xlim(-350, 350)
        ax.set_ylim(-0.01, ymax)
        ax.set_yticks([0.0, round(ymax * 0.72, 2)])
        ax.tick_params(axis="y", labelsize=5.2, length=1.8)
        ax.text(0.015, 0.90, ttl, transform=ax.transAxes, ha="left", va="top",
                fontsize=5.0, fontweight="bold", color="#1A1A1A",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.86), zorder=6)
        if idx < 4:
            ax.tick_params(axis="x", labelbottom=False, length=1.8)
        else:
            ax.set_xticks([-300, -150, 0, 150, 300])
            ax.tick_params(axis="x", labelsize=5.8)
            ax.set_xlabel("Distance from lead SNP (kb)", fontsize=6.4, labelpad=1.8)
        if idx == 2:
            ax.set_ylabel(r"Local Hudson $F_{\mathrm{ST}}$", fontsize=6.4, labelpad=2.5)


def draw_panel_b(ax: plt.Axes, data: dict) -> None:
    hap = data["hap"]
    nodes = hap[hap["section"] == "haplotype_nodes"].copy().reset_index(drop=True)
    edges = hap[hap["section"] == "mst_edges"].copy().reset_index(drop=True)

    bcols = {"D'man": U.RED, "Sardi": U.BLUE, "Timahdite": U.PURPLE, "Lacaune": U.GOLD}
    n_ids = list(nodes["node_or_site_id"])
    te_map = dict(zip(nodes["node_or_site_id"], nodes["carries_target_lead_allele"].astype(int)))
    cnt_map = dict(zip(nodes["node_or_site_id"], nodes["hap_count_total"].astype(int)))
    comp_map = dict(zip(nodes["node_or_site_id"], nodes["breed_composition"].astype(str)))

    assert len(nodes) == 29 and cnt_map["03_B4GALNT2_H01"] == 30 and cnt_map["03_B4GALNT2_H02"] == 12

    adj: dict[str, list[tuple[str, float]]] = {nid: [] for nid in n_ids}
    for r in edges.itertuples(index=False):
        u, v, d = str(r.node_or_site_id), str(r.target_node_id), max(float(r.pos_or_hamming_dist), 1.0)
        if u in adj and v in adj:
            adj[u].append((v, d))
            adj[v].append((u, d))

    rng = np.random.default_rng(108)
    pos = {}
    for nid in n_ids:
        if nid.endswith("_H01"):
            pos[nid] = np.array([1.25, 0.72])
        elif nid.endswith("_H02"):
            pos[nid] = np.array([-1.05, -0.58])
        elif te_map[nid] == 1:
            pos[nid] = np.array([0.85 + rng.uniform(-0.45, 0.75), 0.35 + rng.uniform(-0.55, 0.55)])
        else:
            pos[nid] = np.array([-0.75 + rng.uniform(-0.65, 0.95), -0.25 + rng.uniform(-0.75, 0.75)])

    for _ in range(180):
        forces = {nid: np.zeros(2) for nid in n_ids}
        for u in n_ids:
            for v, w in adj[u]:
                dv = pos[v] - pos[u]
                dist = max(float(np.hypot(dv[0], dv[1])), 1e-4)
                target = 0.25 + 0.03 * min(w, 12.0)
                forces[u] += 0.08 * (dist - target) * (dv / dist)
        for i in range(len(n_ids)):
            for j in range(i + 1, len(n_ids)):
                u, v = n_ids[i], n_ids[j]
                dv = pos[u] - pos[v]
                dist = max(float(np.hypot(dv[0], dv[1])), 0.05)
                if dist < 0.70:
                    f = 0.015 / (dist * dist)
                    forces[u] += f * (dv / dist)
                    forces[v] -= f * (dv / dist)
        for nid in n_ids:
            if nid.endswith("_H01") or nid.endswith("_H02"):
                continue
            pos[nid] += np.clip(forces[nid], -0.14, 0.14)

    radii = {nid: 0.060 + 0.036 * np.sqrt(cnt_map[nid]) for nid in n_ids}
    pos = U.relax_mst_positions(pos, radii, min_gap=0.06, iters=400)

    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    ax.set_aspect("equal")
    ax.set_xlim(xs.min() - 0.50, xs.max() + 0.55)
    ax.set_ylim(ys.min() - 0.52, ys.max() + 0.58)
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
            da = 360.0 * c / tot
            ax.add_patch(Wedge((cx, cy), rad, ang, ang + da, facecolor=bcols.get(b, "#CCCCCC"), edgecolor="white", lw=0.35, zorder=3))
            ang += da
        ec = U.RED if te_map[nid] == 1 else "#444444"
        ax.add_patch(plt.Circle((cx, cy), rad, facecolor="none", edgecolor=ec, lw=1.15 if te_map[nid] == 1 else 0.5, zorder=4))

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    h01, h02 = "03_B4GALNT2_H01", "03_B4GALNT2_H02"
    ax.annotate("Shared " + U.fmt_gene("FecL") + " hub H01 (n = 30):\nD'man 27 | Sardi 2 | Lacaune 1",
                xy=(pos[h01][0], pos[h01][1]), xytext=(xlim[1] - 0.06, ylim[1] - 0.08),
                ha="right", va="top", fontsize=5.0, fontweight="bold", color=U.RED,
                arrowprops=dict(arrowstyle="->", color=U.RED, lw=0.7, shrinkA=1.5, shrinkB=radii[h01] * 22),
                bbox=dict(facecolor="white", edgecolor="#F1C0BC", lw=0.45, pad=1.2, alpha=0.94), zorder=8)
    ax.annotate("Alternative core H02 (n = 12)",
                xy=(pos[h02][0], pos[h02][1]), xytext=(xlim[0] + 0.06, ylim[0] + 0.12),
                ha="left", va="bottom", fontsize=5.0, fontweight="bold", color=U.BLUE,
                arrowprops=dict(arrowstyle="->", color=U.BLUE, lw=0.65, shrinkA=1.5, shrinkB=radii[h02] * 20),
                bbox=dict(facecolor="white", edgecolor="#C8D8EC", lw=0.45, pad=1.1, alpha=0.93), zorder=8)

    leg_h = [Patch(facecolor=U.RED, label="D'man"), Patch(facecolor=U.BLUE, label="Sardi"),
             Patch(facecolor=U.PURPLE, label="Timahdite"), Patch(facecolor=U.GOLD, label="Lacaune")]
    ax.legend(handles=leg_h, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2,
              fontsize=4.75, frameon=True, facecolor="white", edgecolor="#DDDDDD",
              handletextpad=0.25, columnspacing=0.45, borderpad=0.2)
    ax.set_title(U.fmt_gene("B4GALNT2\u2013IGF2BP1") + " (" + U.fmt_gene("FecL") + ") 25-SNP network",
                 fontsize=6.7, fontweight="bold", loc="left", pad=4.0)


def draw_panel_c(ax: plt.Axes, data: dict) -> None:
    ec, es = data["ehh_curves"], data["ehh_sum"]

    def get_row(loc: str, grp: str, role: str):
        s = es[(es["locus"] == loc) & (es["group"] == grp) & (es["role"] == role) & (es["subset"] == "target")].iloc[0]
        c = ec[(ec["locus"] == loc) & (ec["group"] == grp) & (ec["role"] == role) & (ec["subset"] == "target")].sort_values("offset_kb")
        return s, c

    s_ed, c_ed = get_row("06_EDN3", "06_Timahdite_vs_Sardi", "lead")
    s_bn, c_bn = get_row("09_BNC2", "07_Timahdite_vs_Dman", "lead")
    s_sl, c_sl = get_row("02_SLC45A2", "06_Timahdite_vs_Sardi", "lead_coding_SLC45A2_pS436N")

    spec = [
        (c_ed, U.PURPLE, U.fmt_gene("EDN3") + f" ({s_ed['iHH_cutoff005_target_enriched_kb']:.1f} vs {s_ed['iHH_cutoff005_alternative_kb']:.1f} kb, {s_ed['iHH_cutoff005_ratio']:.2f}\u00d7)"),
        (c_bn, U.BLUE,   U.fmt_gene("BNC2") + f" ({s_bn['iHH_cutoff005_target_enriched_kb']:.1f} vs {s_bn['iHH_cutoff005_alternative_kb']:.1f} kb, {s_bn['iHH_cutoff005_ratio']:.2f}\u00d7)"),
        (c_sl, U.RED,    U.fmt_gene("SLC45A2") + f" ({s_sl['iHH_cutoff005_target_enriched_kb']:.1f} vs {s_sl['iHH_cutoff005_alternative_kb']:.1f} kb, {s_sl['iHH_cutoff005_ratio']:.2f}\u00d7)"),
    ]
    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.75, zorder=1)
    for sub, col, lbl in spec:
        ax.plot(sub["offset_kb"], sub["EHH_target_enriched"], color=col, lw=1.25, zorder=4, label=lbl)
        ax.plot(sub["offset_kb"], sub["EHH_alternative"], color=col, ls=":", lw=0.95, alpha=0.80, zorder=3)

    ax.set_xlim(-305, 305)
    ax.set_ylim(-0.03, 1.32)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.tick_params(labelsize=6.0)
    ax.set_xlabel("Distance from lead SNP (kb; solid = target-enriched, dotted = alternative)", fontsize=5.8, labelpad=2.0)
    ax.set_ylabel("EHH in Timahdite sheep", fontsize=6.4, labelpad=2.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995),
              fontsize=4.75, handlelength=1.2, handletextpad=0.30, labelspacing=0.22,
              frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)


def draw_panel_d(ax: plt.Axes, data: dict) -> None:
    orth = data["orth"].copy()
    order_b = ["D'man Sheep", "Timahdite Sheep", "Sardi Sheep", "Lacaune Sheep"]
    orth["bord"] = orth["Breed"].map({b: i for i, b in enumerate(order_b)})
    orth = orth.sort_values(["bord", "dosage_B4GALNT2_OMIA440_11_25834419", "dosage_SLC45A2_16_42010108", "IID"],
                            ascending=[True, False, False, True]).reset_index(drop=True)

    dcols = [
        "dosage_B4GALNT2_OMIA440_11_25834419",
        "dosage_B4GALNT2_OMIA439_11_25929884",
        "dosage_RXFP2_10_31031007",
        "dosage_SLC45A2_16_42010108",
        "dosage_EDN3_13_59375789",
        "dosage_BNC2_2_91882774",
    ]
    rlbls = [
        U.fmt_gene("B4GALNT2") + "\n(" + U.fmt_gene("FecL") + " lead)",
        U.fmt_gene("B4GALNT2") + "\n(intronic)",
        U.fmt_gene("RXFP2") + "\n(horn)",
        U.fmt_gene("SLC45A2") + "\n(missense)",
        U.fmt_gene("EDN3") + "\n(coat color)",
        U.fmt_gene("BNC2") + "\n(coat color)",
    ]
    mat = orth[dcols].fillna(-1).to_numpy(dtype=float).T
    cmap = ListedColormap(["#EEEEEE", "#E5E8EC", "#F5A25D", U.RED])
    mat_idx = np.where(mat < 0, 0, np.clip(np.round(mat).astype(int) + 1, 1, 3))
    ax.imshow(mat_idx, aspect="auto", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")

    counts = [int((orth["Breed"] == b).sum()) for b in order_b]
    short_b = ["D'man (29)", "Timahdite (16)", "Sardi (27)", "Lacaune (30)"]
    cur = 0
    for cnt, sb in zip(counts, short_b):
        if cur > 0:
            ax.axvline(cur - 0.5, color="#111111", lw=1.0, zorder=5)
        ax.text(cur + cnt / 2.0 - 0.5, -0.72, sb, ha="center", va="bottom",
                fontsize=5.2, fontweight="bold", color="#222222")
        cur += cnt
    ax.axhline(2.5, color="#222222", lw=0.85, ls="--", zorder=5)

    ax.set_yticks(range(6))
    ax.set_yticklabels(rlbls, fontsize=5.35)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_xlabel("102 sheep (72 Moroccan + 30 Lacaune)", fontsize=6.1, labelpad=3.0)

    leg_h = [
        Patch(facecolor="none", edgecolor="none", label="Target-enriched allele copies:"),
        Patch(facecolor="#E5E8EC", edgecolor="#BBBBBB", label="0"),
        Patch(facecolor="#F5A25D", label="1"),
        Patch(facecolor=U.RED, label="2"),
    ]
    ax.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.48, -0.27), ncol=4,
              frameon=False, fontsize=5.1, handlelength=0.9, handletextpad=0.25, columnspacing=0.55)


def draw_panel_e(ax: plt.Axes, data: dict) -> None:
    orth = data["orth"]
    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.5, zorder=0)
    ax.axhline(0.0, color="#999999", ls="--", lw=0.7, zorder=1)
    ax.axvline(0.0, color="#999999", ls="--", lw=0.7, zorder=1)

    styles = [
        ("D'man Sheep",     "D'man (n = 29)",     U.RED,     "o", 26, ( 0.045,  0.155, "left")),
        ("Timahdite Sheep", "Timahdite (n = 16)", U.PURPLE,  "s", 26, ( 0.10,  0.05, "left")),
        ("Sardi Sheep",     "Sardi (n = 27)",     U.BLUE,    "^", 26, ( 0.14,  0.07, "left")),
        ("Lacaune Sheep",   "Lacaune (n = 30)",   "#8E99A4", "D", 20, ( 0.12, -0.055, "left")),
    ]
    for bname, blbl, col, mk, sz, (dx, dy, ha) in styles:
        sub = orth[orth["Breed"] == bname]
        xs = sub["dma_axis_prol_horn_shap"].to_numpy(dtype=float)
        ys = sub["tim_axis_pigmentation_shap"].to_numpy(dtype=float)
        ax.scatter(xs, ys, s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.4, alpha=0.84, label=blbl, zorder=4)
        mx, my = float(xs.mean()), float(ys.mean())
        ax.scatter([mx], [my], s=78, color=col, marker="*", edgecolors="#111111", linewidths=0.55, zorder=6)
        ax.annotate(f"{U.clean_breed_name(bname)} ({mx:+.4f}, {my:+.4f})", xy=(mx, my), xytext=(mx + dx, my + dy),
                    ha=ha, va="center", fontsize=5.7, fontweight="bold", color=col if col != "#8E99A4" else "#555555",
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.65, shrinkA=1.5, shrinkB=4.0),
                    bbox=dict(facecolor="white", edgecolor="#DDDDDD", lw=0.4, pad=1.1, alpha=0.93), zorder=7)

    lac_c = orth[(orth["Breed"] == "Lacaune Sheep") & (orth["dma_axis_prol_horn_shap"] > 0.15)]
    if len(lac_c) > 0:
        lx = float(lac_c["dma_axis_prol_horn_shap"].mean())
        ly = float(lac_c["tim_axis_pigmentation_shap"].mean())
        ax.annotate("2 Lacaune " + U.fmt_gene("FecL") + " carriers", xy=(lx, ly), xytext=(lx + 0.09, ly - 0.045),
                    ha="left", va="center", fontsize=5.3, color="#555555",
                    arrowprops=dict(arrowstyle="->", color="#777777", lw=0.6, shrinkA=1.0, shrinkB=3.0),
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88), zorder=7)

    ax.set_xlim(-0.08, 0.86)
    ax.set_ylim(-0.095, 0.49)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.tick_params(labelsize=6.2)
    ax.set_xlabel("SHAP toward D'man (" + U.fmt_gene("B4GALNT2") + " + " + U.fmt_gene("RXFP2") + ")", fontsize=6.9, labelpad=2.5)
    ax.set_ylabel("SHAP toward Timahdite\n(" + U.fmt_gene("SLC45A2") + " + " + U.fmt_gene("EDN3") + " + " + U.fmt_gene("BNC2") + ")", fontsize=6.5, labelpad=2.5)
    ax.legend(loc="upper right", bbox_to_anchor=(0.992, 0.985), ncol=2,
              fontsize=5.8, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)


def main() -> None:
    U.setup_rcparams()
    data = load_fig6_data()

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 216.0 * U.MM_TO_IN))
    gs_outer = fig.add_gridspec(3, 1, height_ratios=[1.22, 0.88, 0.92],
                                left=0.095, right=0.984, top=0.968, bottom=0.052, hspace=0.34)

    gs_ab = gs_outer[0].subgridspec(1, 2, width_ratios=[1.05, 1.00], wspace=0.14)
    gs_a5 = gs_ab[0].subgridspec(5, 1, hspace=0.14)
    axes_a = [fig.add_subplot(gs_a5[i]) for i in range(5)]
    ax_b = fig.add_subplot(gs_ab[1])

    gs_cd = gs_outer[1].subgridspec(1, 2, width_ratios=[1.02, 1.00], wspace=0.32)
    ax_c = fig.add_subplot(gs_cd[0])
    ax_d = fig.add_subplot(gs_cd[1])

    ax_e = fig.add_subplot(gs_outer[2])

    draw_panel_a(axes_a, data)
    draw_panel_b(ax_b, data)
    draw_panel_c(ax_c, data)
    draw_panel_d(ax_d, data)
    draw_panel_e(ax_e, data)

    U.add_panel_label(fig, axes_a[0], "A", dx=-0.080, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_b,      "B", dx=-0.036, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_c,      "C", dx=-0.080, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_d,      "D", dx=-0.086, dy=0.014, fontsize=10.5)
    U.add_panel_label(fig, ax_e,      "E", dx=-0.080, dy=0.010, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. 6 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. 6 text outside canvas: {outside}"

    U.save_figure(fig, "Fig6_moroccan_selection_signatures", dpi=600)
    plt.close(fig)
    print("Fig. 6 final complete!")


if __name__ == "__main__":
    main()
