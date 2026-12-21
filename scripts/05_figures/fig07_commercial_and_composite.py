#!/usr/bin/env python3
"""Build SheepID final Fig. 7 (Fig7_commercial_and_composite_breeds.png / .pdf; strictly v09 selscan + Beagle 5.5):
  A: ROH length-class hierarchy across 3 breeding systems (full labels Commercial/Cultivated/Local;
     concise KW significance stars replacing 3-line stats box)
  B: Top-2 commercial sweeps standard selscan --ehh (EFR FGF7-FBN1 297.6 vs 50.3 kb & SAM PPARGC1A
     54.8 vs 1.3 kb + SAM ROH >= 0.5 Mb; NO 3-line left stats box)
  C: DairyMeade Chr7 ancestry mosaic & FGF7-FBN1 trough (27.00% lowest 1%, 40.85%)
  D: Whole-autosome FGF7-FBN1 25-SNP network (EFR core H05 14/14, 0/40 DME; 80.0% 32/40 COO/ROM; 3 DME recombinants)
  E: Left = Chahar dual-source target-enriched allele frequency (CHA IGFBP4 = 53.8% only; NO red arrow/box -> Fig. S8D);
     Right = Chahar mean signed SHAP (+0.0291 vs +0.0183)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Wedge
import numpy as np
import pandas as pd

import common as U


def load_fig7_data() -> dict:
    bdict = pd.read_csv(U.IN_DIR / "breed_dict_ch2.tsv", sep="\t")
    bdict["Breeding_system"] = bdict["display_group_order"].map(U.system_from_group)
    roh = pd.read_csv(U.IN_DIR / "fig7_roh_classes.tsv", sep="\t", low_memory=False)
    sw = pd.read_csv(U.IN_DIR / "fig7_efr_sam_tracks.tsv", sep="\t", low_memory=False)
    comp = pd.read_csv(U.IN_DIR / "fig7_dme_f2.tsv", sep="\t", low_memory=False)
    eaf = pd.read_csv(U.IN_DIR / "fig4b_af44.tsv", sep="\t")
    f4b = pd.read_csv(U.IN_DIR / "fig4b_16x44.tsv", sep="\t")
    return {
        "bdict": bdict, "roh": roh, "sw": sw, "comp": comp, "eaf": eaf, "f4b": f4b,
        "ehh_curves": pd.read_csv(U.IN_DIR / "v09_ehh_curves.tsv.gz", sep="\t"),
        "ehh_sum": pd.read_csv(U.IN_DIR / "v09_ehh_summary.tsv", sep="\t"),
        "hap_fgf7": pd.read_csv(U.IN_DIR / "v09_hap25_dir/08_FGF7_FBN1_hap25_network.tsv", sep="\t"),
    }


def draw_panel_a(ax: plt.Axes, data: dict) -> None:
    roh = data["roh"]
    bdict = data["bdict"]
    b2sys = dict(zip(bdict["Breed"], bdict["Breeding_system"]))
    brd = roh[roh["record_level"] == "breed_summary"].copy()
    brd["Breeding_system"] = brd["Breed"].map(b2sys)

    sys_spec = [
        ("Specialized_commercial", "Commercial\n(16)"),
        ("Chinese_cultivated",     "Cultivated\n(4)"),
        ("Local",                  "Local\n(24)"),
    ]
    rep_spec = [
        ("DairyMeade Sheep", "DME"),
        ("South African Mutton Merino Sheep", "SAM"),
        ("East Friesian Sheep", "EFR"),
        ("Yunnan Semi Fine Wool Sheep", "YSF"),
        ("Hu Sheep", "HUS"),
        ("Chahar Sheep", "CHA"),
    ]
    labels, c1, c2, c3, tot = [], [], [], [], []
    for rkey, rlbl in sys_spec:
        sub = brd[brd["Breeding_system"] == rkey]
        labels.append(rlbl)
        c1.append(float(sub["mean_FROH_0.5-1Mb"].mean()) * 100.0)
        c2.append(float(sub["mean_FROH_1-2Mb"].mean()) * 100.0)
        c3.append(float(sub["mean_FROH_>=2Mb"].mean()) * 100.0)
        tot.append(float(sub["mean_FROH_total"].mean()) * 100.0)
    bmap = brd.set_index("Breed")
    for bname, code in rep_spec:
        labels.append(code)
        c1.append(float(bmap.loc[bname, "mean_FROH_0.5-1Mb"]) * 100.0)
        c2.append(float(bmap.loc[bname, "mean_FROH_1-2Mb"]) * 100.0)
        c3.append(float(bmap.loc[bname, "mean_FROH_>=2Mb"]) * 100.0)
        tot.append(float(bmap.loc[bname, "mean_FROH_total"]) * 100.0)

    x = np.array([0.0, 1.42, 2.84, 4.32, 5.30, 6.28, 7.26, 8.24, 9.22])
    c1, c2, c3, tot = np.array(c1), np.array(c2), np.array(c3), np.array(tot)
    w = 0.68

    ax.set_axisbelow(True)
    ax.grid(axis="y", color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvline(3.58, color="#888888", ls="--", lw=0.75, zorder=2)

    ax.bar(x, c1, width=w, color=U.LIGHTBLUE, zorder=3, label="0.5\u20131 Mb")
    ax.bar(x, c2, bottom=c1, width=w, color=U.GOLD, zorder=3, label="1\u20132 Mb")
    ax.bar(x, c3, bottom=c1 + c2, width=w, color=U.RED, zorder=3, label="\u22652 Mb")

    for xi, tv in zip(x, tot):
        ax.text(xi, tv + 0.18, f"{tv:.2f}%", ha="center", va="bottom", fontsize=4.95, fontweight="bold", color="#222222")

    # Concise Kruskal-Wallis significance bracket over the 3 breeding systems
    ax.plot([0.0, 0.0, 2.84, 2.84], [5.45, 5.75, 5.75, 5.45], color="#333333", lw=0.7, zorder=5)
    ax.text(1.42, 5.88, r"KW *** ($P < 10^{-4}$)", ha="center", va="bottom", fontsize=5.15, fontweight="bold", color="#222222")

    ax.set_xlim(-0.72, 9.88)
    ax.set_ylim(0, 13.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=4.95)
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.tick_params(axis="y", labelsize=6.0)
    ax.set_ylabel(r"Mean genomic $F_{\mathrm{ROH}}$ (%)", fontsize=6.4, labelpad=2.0)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=1, frameon=True,
              facecolor="white", edgecolor="#DDDDDD", fontsize=5.0,
              handletextpad=0.30, labelspacing=0.22, borderpad=0.22)


def draw_panel_b(ax: plt.Axes, data: dict) -> None:
    ec, es, sw = data["ehh_curves"], data["ehh_sum"], data["sw"]

    efr_e = ec[(ec["locus"] == "08_FGF7_FBN1") & (ec["group"] == "09_EastFriesian_vs_Other43") & (ec["role"] == "lead") & (ec["subset"] == "target")].sort_values("offset_kb")
    sam_e = ec[(ec["locus"] == "11_PPARGC1A") & (ec["group"] == "11_SAMM_vs_Other43") & (ec["role"] == "lead") & (ec["subset"] == "target")].sort_values("offset_kb")
    efr_s = es[(es["locus"] == "08_FGF7_FBN1") & (es["group"] == "09_EastFriesian_vs_Other43") & (es["role"] == "lead") & (es["subset"] == "target")].iloc[0]
    sam_s = es[(es["locus"] == "11_PPARGC1A") & (es["group"] == "11_SAMM_vs_Other43") & (es["role"] == "lead") & (es["subset"] == "target")].iloc[0]

    sam_t = sw[(sw["locus_code"] == "11_PPARGC1A") & (sw["record_type"] == "LOCAL_TRACK") & (sw["comparison"] == "SAM_vs_Other43")].sort_values("offset_from_lead_kb")
    sam_t = sam_t[sam_t["offset_from_lead_kb"].abs() <= 300]

    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.75, zorder=1)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color("#B87300")
    ax_r.spines["right"].set_linewidth(0.55)
    rx = sam_t["offset_from_lead_kb"].to_numpy(dtype=float)
    ry = sam_t["roh_rate_target"].to_numpy(dtype=float) * 100.0
    ax_r.fill_between(rx, 0, ry, color=U.GOLD, alpha=0.22, lw=0, zorder=1)
    l_roh = ax_r.plot(rx, ry, color=U.GOLD, ls="--", lw=0.95, zorder=2, label="SAM " + U.fmt_gene("PPARGC1A") + " ROH \u2265 0.5 Mb")
    ax_r.set_ylim(0, 54)
    ax_r.set_yticks([0, 20, 40])
    ax_r.tick_params(axis="y", colors="#A36200", labelsize=5.9)
    ax_r.set_ylabel("SAM ROH \u2265 0.5 Mb (%)", color="#A36200", fontsize=6.2, labelpad=1.8)

    efr_ratio = U.fmt_half_up(float(efr_s["iHH_cutoff005_ratio"]), 2)
    sam_ratio = U.fmt_half_up(float(sam_s["iHH_cutoff005_ratio"]), 2)
    l1 = ax.plot(efr_e["offset_kb"], efr_e["EHH_target_enriched"], color=U.RED, lw=1.35, zorder=5,
                 label="EFR " + U.fmt_gene("FGF7\u2013FBN1") + f" ({efr_s['iHH_cutoff005_target_enriched_kb']:.1f} vs {efr_s['iHH_cutoff005_alternative_kb']:.1f} kb, {efr_ratio}\u00d7)")
    ax.plot(efr_e["offset_kb"], efr_e["EHH_alternative"], color=U.RED, ls=":", lw=0.9, alpha=0.78, zorder=3)
    l2 = ax.plot(sam_e["offset_kb"], sam_e["EHH_target_enriched"], color=U.BLUE, lw=1.35, zorder=5,
                 label="SAM " + U.fmt_gene("PPARGC1A") + f" ({sam_s['iHH_cutoff005_target_enriched_kb']:.1f} vs {sam_s['iHH_cutoff005_alternative_kb']:.1f} kb, {sam_ratio}\u00d7)")
    ax.plot(sam_e["offset_kb"], sam_e["EHH_alternative"], color=U.BLUE, ls=":", lw=0.9, alpha=0.78, zorder=3)

    ax.set_xlim(-305, 305)
    ax.set_ylim(-0.03, 1.34)
    ax.set_xticks([-300, -150, 0, 150, 300])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.tick_params(labelsize=6.0)
    ax.set_xlabel("Distance from lead SNP (kb; solid = target-enriched, dotted = alternative)", fontsize=5.65, labelpad=2.0)
    ax.set_ylabel("Extended haplotype homozygosity (EHH)", fontsize=6.3, labelpad=2.0)

    ax.legend(l1 + l2 + l_roh, [l.get_label() for l in l1 + l2 + l_roh],
              loc="upper center", bbox_to_anchor=(0.50, 0.995),
              fontsize=4.55, handlelength=1.2, handletextpad=0.28, labelspacing=0.18,
              frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)


def draw_panel_c(ax: plt.Axes, data: dict) -> None:
    comp = data["comp"]
    w = comp[comp["section"] == "dme_1mb_window"].copy()
    def parse_kv(s: str) -> dict[str, float]:
        return {p.split("=")[0].strip(): float(p.split("=")[1].strip()) for p in str(s).split(";") if "=" in p}

    w["chr_num"] = w["locus_code"].str.replace("chr", "", regex=False).astype(int)
    w["start_mb"] = w["locus_label"].str.split("-").str[0].astype(float) / 1e6
    w["alpha01"] = w["haplotype_seq"].map(lambda s: parse_kv(s)["alpha_EFR_01"])
    gw_med = float(w["alpha01"].median()) * 100.0

    c7 = w[w["chr_num"] == 7].sort_values("start_mb").reset_index(drop=True)
    x = c7["start_mb"].to_numpy() + 0.5
    y = c7["alpha01"].to_numpy() * 100.0
    y_sm = pd.Series(y).rolling(3, center=True, min_periods=1).mean().to_numpy()

    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvspan(59.0, 63.5, color=U.RED, alpha=0.14, zorder=1)
    ax.axhline(87.5, color="#555555", ls="--", lw=0.8, zorder=2, label="Pedigree expectation (7/8 = 87.5%)")
    ax.axhline(gw_med, color=U.BLUE, ls=":", lw=0.95, zorder=2, label=f"Genome-wide median ({gw_med:.2f}%)")
    ax.plot(x, y, color=U.LIGHTBLUE, lw=0.75, alpha=0.78, zorder=3, label="Chr7 1-Mb raw")
    ax.plot(x, y_sm, color=U.BLUE, lw=1.35, zorder=4, label="Chr7 3-Mb smoothed")

    ax.annotate(U.fmt_gene("FGF7\u2013FBN1") + " maternal trough\n61\u201362 Mb: 27.00% (lowest 1%)\n62\u201363 Mb: 40.85%",
                xy=(61.5, 27.0), xytext=(10.0, 34.0), ha="left", va="center",
                fontsize=4.9, fontweight="bold", color=U.RED,
                arrowprops=dict(arrowstyle="->", color=U.RED, lw=0.75, shrinkA=1.5, shrinkB=2.5),
                bbox=dict(facecolor="white", edgecolor="#F1C0BC", lw=0.45, pad=1.2, alpha=0.94), zorder=7)

    ax.set_xlim(0, 108.5)
    ax.set_ylim(10, 106)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.tick_params(labelsize=6.0)
    ax.set_xlabel("Chromosome 7 position (Mb)", fontsize=6.4, labelpad=2.0)
    ax.set_ylabel(r"Local EFR ancestry $\alpha_{\mathrm{EFR}}$ (%)", fontsize=6.3, labelpad=2.0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2, frameon=True, facecolor="white",
              edgecolor="#DDDDDD", fontsize=4.6, handlelength=1.2, columnspacing=0.6, borderpad=0.22)


def draw_panel_d(ax: plt.Axes, data: dict) -> None:
    hap = data["hap_fgf7"]
    nodes = hap[hap["section"] == "haplotype_nodes"].copy().reset_index(drop=True)
    edges = hap[hap["section"] == "mst_edges"].copy().reset_index(drop=True)

    bcols = {"East Friesian": U.RED, "DairyMeade": U.GOLD, "Coopworth": U.BLUE, "Romney": U.GREEN}
    n_ids = list(nodes["node_or_site_id"])
    te_map = dict(zip(nodes["node_or_site_id"], nodes["carries_target_lead_allele"].astype(int)))
    cnt_map = dict(zip(nodes["node_or_site_id"], nodes["hap_count_total"].astype(int)))
    comp_map = dict(zip(nodes["node_or_site_id"], nodes["breed_composition"].astype(str)))

    assert cnt_map["08_FGF7_FBN1_H05"] == 14

    manual_xy = {
        "08_FGF7_FBN1_H01": (-1.25, -0.15), "08_FGF7_FBN1_H02": (-0.40, -0.58),
        "08_FGF7_FBN1_H03": (-0.65,  0.55), "08_FGF7_FBN1_H04": (-1.45,  0.65),
        "08_FGF7_FBN1_H06": (-0.10, -0.05), "08_FGF7_FBN1_H07": (-1.75, -0.75),
        "08_FGF7_FBN1_H08": (-0.85, -0.95), "08_FGF7_FBN1_H09": ( 0.35, -0.78),
        "08_FGF7_FBN1_H10": (-0.25,  0.92), "08_FGF7_FBN1_H11": (-1.78,  0.12),
        "08_FGF7_FBN1_H05": ( 1.35,  0.48), "08_FGF7_FBN1_H12": ( 0.62,  0.58),
        "08_FGF7_FBN1_H14": ( 1.05,  0.02), "08_FGF7_FBN1_H13": ( 1.62, -0.18),
        "08_FGF7_FBN1_H15": ( 1.12, -0.55),
    }
    pos = {nid: np.array(manual_xy.get(nid, (0.0, 0.0)), dtype=float) for nid in n_ids}
    radii = {nid: 0.068 + 0.036 * np.sqrt(cnt_map[nid]) for nid in n_ids}
    pos = U.relax_mst_positions(pos, radii, min_gap=0.08, iters=300)

    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    ax.set_aspect("equal")
    ax.set_xlim(xs.min() - 0.45, xs.max() + 0.55)
    ax.set_ylim(ys.min() - 0.55, ys.max() + 0.55)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#D5D5D5")
        sp.set_linewidth(0.55)

    for r in edges.itertuples(index=False):
        u, v = str(r.node_or_site_id), str(r.target_node_id)
        if u in pos and v in pos:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#B5B5B5", lw=0.7, zorder=1)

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
        ax.add_patch(plt.Circle((cx, cy), rad, facecolor="none", edgecolor=ec, lw=1.2 if te_map[nid] == 1 else 0.5, zorder=4))

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.annotate("EFR core H05 (14/14 target-enriched;\n0/40 DME)",
                xy=pos["08_FGF7_FBN1_H05"], xytext=(xlim[1] - 0.05, ylim[1] - 0.06),
                ha="right", va="top", fontsize=4.8, fontweight="bold", color=U.RED,
                arrowprops=dict(arrowstyle="->", color=U.RED, lw=0.7, shrinkA=1.5, shrinkB=radii["08_FGF7_FBN1_H05"] * 22),
                bbox=dict(facecolor="white", edgecolor="#F1C0BC", lw=0.45, pad=1.1, alpha=0.94), zorder=8)
    ax.annotate("3 DME target-enriched\nrecombinants",
                xy=pos["08_FGF7_FBN1_H13"], xytext=(xlim[1] - 0.05, ylim[0] + 0.08),
                ha="right", va="bottom", fontsize=4.8, fontweight="bold", color="#9C6200",
                arrowprops=dict(arrowstyle="->", color=U.GOLD, lw=0.7, shrinkA=1.5, shrinkB=8),
                bbox=dict(facecolor="white", edgecolor="#F5D593", lw=0.45, pad=1.1, alpha=0.94), zorder=8)
    ax.annotate("80.0% (32/40) DME match\nmaternal COO/ROM (\u22642 SNPs)",
                xy=pos["08_FGF7_FBN1_H01"], xytext=(xlim[0] + 0.05, ylim[0] + 0.08),
                ha="left", va="bottom", fontsize=4.8, fontweight="bold", color=U.BLUE,
                arrowprops=dict(arrowstyle="->", color=U.BLUE, lw=0.65, shrinkA=1.5, shrinkB=radii["08_FGF7_FBN1_H01"] * 18),
                bbox=dict(facecolor="white", edgecolor="#C8D8EC", lw=0.45, pad=1.1, alpha=0.94), zorder=8)

    leg_h = [Patch(facecolor=U.RED, label="EFR"), Patch(facecolor=U.GOLD, label="DME"),
             Patch(facecolor=U.BLUE, label="COO"), Patch(facecolor=U.GREEN, label="ROM")]
    ax.legend(handles=leg_h, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2,
              fontsize=4.7, frameon=True, facecolor="white", edgecolor="#DDDDDD",
              handletextpad=0.25, columnspacing=0.45, borderpad=0.2)
    ax.set_title(U.fmt_gene("FGF7\u2013FBN1") + " 25-SNP network", fontsize=6.7, fontweight="bold", loc="left", pad=4.0)


def draw_panel_e(axes: tuple[plt.Axes, plt.Axes], data: dict) -> None:
    ax_l, ax_r = axes
    eaf, f4b, comp = data["eaf"], data["f4b"], data["comp"]
    sh = comp[comp["section"] == "breed_haplotype_sharing"]

    def get_phased_freq(locus: str, breed: str) -> float:
        sub = sh[(sh["locus_code"] == locus) & (sh["node_or_site_id"] == breed)]
        if len(sub) > 0:
            m = re.search(r"lead_freq_target=([0-9.]+)", str(sub.iloc[0]["haplotype_seq"]))
            if m:
                return float(m.group(1)) * 100.0
        sub2 = sh[(sh["locus_code"] == locus) & (sh["target_node_id"] == breed)]
        if len(sub2) > 0:
            m = re.search(r"lead_freq_source=([0-9.]+)", str(sub2.iloc[0]["haplotype_seq"]))
            if m:
                return float(m.group(1)) * 100.0
        return 0.0

    def get_raw_eaf(display_label: str, breed: str) -> float:
        sub = eaf[(eaf["display_label"] == display_label) & (eaf["breed"] == breed)]
        return float(sub["EAF"].iloc[0]) * 100.0 if len(sub) > 0 else 0.0

    breeds = [
        ("South African Mutton Merino Sheep", "SAM"),
        ("Chahar Sheep",                      "CHA"),
        ("Chinese Merino Sheep",              "CHM"),
        ("Northeast Fine-wool Sheep",         "NFW"),
        ("Australian Merino Sheep",           "AME"),
        ("Ujimqin Sheep",                     "UJM"),
        ("Hu Sheep",                          "HUS"),
    ]
    codes = [c for _, c in breeds]
    f_ppar = [get_phased_freq("11_PPARGC1A", b) for b, _ in breeds]
    f_igf = [get_raw_eaf("IGFBP4", b) for b, _ in breeds]
    assert abs(f_igf[1] - 53.8462) < 0.05

    x = np.arange(len(codes))
    w = 0.36
    ax_l.set_axisbelow(True)
    ax_l.grid(axis="y", color=U.GRID_COLOR, lw=0.45, zorder=0)

    b1 = ax_l.bar(x - w / 2 - 0.015, f_ppar, width=w, color=U.RED, zorder=3, label=U.fmt_gene("PPARGC1A") + " (paternal SAM)")
    b2 = ax_l.bar(x + w / 2 + 0.015, f_igf,  width=w, color=U.BLUE, zorder=3, label=U.fmt_gene("IGFBP4") + " (local-enriched)")

    for i, (r1, v1, r2, v2) in enumerate(zip(b1, f_ppar, b2, f_igf)):
        if v1 > 0.1:
            ax_l.text(r1.get_x() + r1.get_width() / 2, v1 + 1.3, f"{v1:.1f}%", ha="center", va="bottom",
                      fontsize=5.4, fontweight="bold", color=U.RED)
        if v2 > 0.1:
            ax_l.text(r2.get_x() + r2.get_width() / 2, v2 + 1.3, f"{v2:.1f}%", ha="center", va="bottom",
                      fontsize=5.4, fontweight="bold", color=U.BLUE)

    ax_l.set_xlim(-0.55, len(codes) - 0.45)
    ax_l.set_ylim(0, 88)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(codes, fontsize=6.2)
    ax_l.set_yticks([0, 20, 40, 60, 80])
    ax_l.tick_params(axis="y", labelsize=6.0)
    ax_l.set_ylabel("Target-enriched allele frequency (%)", fontsize=6.4, labelpad=2.0)
    ax_l.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor="white",
                edgecolor="#DDDDDD", fontsize=5.3, handletextpad=0.3)

    cha_igf = float(f4b[(f4b["breed"] == "Chahar Sheep") & (f4b["display_label"] == "IGFBP4")]["mean_signed_locus_SHAP"].iloc[0])
    cha_ppar = float(f4b[(f4b["breed"] == "Chahar Sheep") & (f4b["display_label"] == "PPARGC1A")]["mean_signed_locus_SHAP"].iloc[0])

    ax_r.set_axisbelow(True)
    ax_r.grid(axis="y", color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax_r.bar([0, 1], [cha_igf, cha_ppar], width=0.52, color=[U.BLUE, U.RED], zorder=3)
    ax_r.text(0, cha_igf + 0.0012, f"+{cha_igf:.4f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=U.BLUE)
    ax_r.text(1, cha_ppar + 0.0012, f"+{cha_ppar:.4f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=U.RED)
    ax_r.set_xlim(-0.55, 1.55)
    ax_r.set_ylim(0, 0.038)
    ax_r.set_xticks([0, 1])
    ax_r.set_xticklabels([U.fmt_gene("IGFBP4") + "\n(1 SNP)", U.fmt_gene("PPARGC1A") + "\n(12 SNPs)"], fontsize=5.8)
    ax_r.set_yticks([0.0, 0.01, 0.02, 0.03])
    ax_r.tick_params(axis="y", labelsize=5.9)
    ax_r.set_ylabel("Chahar mean signed SHAP", fontsize=6.3, labelpad=2.0)


def main() -> None:
    U.setup_rcparams()
    data = load_fig7_data()

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 214.0 * U.MM_TO_IN))
    gs_outer = fig.add_gridspec(3, 1, height_ratios=[1.02, 1.02, 0.90],
                                left=0.088, right=0.935, top=0.968, bottom=0.048, hspace=0.33)

    gs_ab = gs_outer[0].subgridspec(1, 2, wspace=0.28)
    ax_a, ax_b = fig.add_subplot(gs_ab[0]), fig.add_subplot(gs_ab[1])

    gs_cd = gs_outer[1].subgridspec(1, 2, width_ratios=[1.05, 1.00], wspace=0.14)
    ax_c, ax_d = fig.add_subplot(gs_cd[0]), fig.add_subplot(gs_cd[1])

    gs_e = gs_outer[2].subgridspec(1, 2, width_ratios=[2.15, 0.95], wspace=0.26)
    ax_el, ax_er = fig.add_subplot(gs_e[0]), fig.add_subplot(gs_e[1])

    draw_panel_a(ax_a, data)
    draw_panel_b(ax_b, data)
    draw_panel_c(ax_c, data)
    draw_panel_d(ax_d, data)
    draw_panel_e((ax_el, ax_er), data)

    U.add_panel_label(fig, ax_a,  "A", dx=-0.075, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_b,  "B", dx=-0.055, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_c,  "C", dx=-0.075, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_d,  "D", dx=-0.036, dy=0.010, fontsize=10.5)
    U.add_panel_label(fig, ax_el, "E", dx=-0.075, dy=0.010, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. 7 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. 7 text outside canvas: {outside}"

    U.save_figure(fig, "Fig7_commercial_and_composite_breeds", dpi=600)
    plt.close(fig)
    print("Fig. 7 final complete!")


if __name__ == "__main__":
    main()
