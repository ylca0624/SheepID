#!/usr/bin/env python3
"""Build SheepID final Fig. 4 (Fig4_genomic_attribution_and_architecture.png / .pdf):
  A: 50,000-SNP genome-wide SHAP Manhattan (DUSP27 shifted right, Top 1% at Chr18-22, IGFBP4 raised)
  B: 16 candidate regions x 44 breeds region-level summed SHAP bubble heatmap (unified G1-G12 palette)
  C: 3 enrichment panels (RefSeq Top 1%, SheepQTLdb Top 5% with Wool/coat RED + FDR legend,
     SheepGTEx cis-eQTL +-25 kb with Longissimus muscle spelled out)
  D: 16-region +-500 kb composite selective sweep profile (concise 2-line permutation box)
  E: N50 by breeding system (Commercial/Cultivated/Local, Cultivated median 2,065) & N50 vs FROH
     (nearest FST text removed, moved to Fig. S5B)
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

import common as U

CHR_LEN_V1 = {
    1: 299094385, 2: 263307157, 3: 242764652, 4: 127084888, 5: 116658962,
    6: 125483692, 7: 108458732, 8: 97434857, 9: 101266196, 10: 94158006,
    11: 66858230, 12: 86670917, 13: 89682722, 14: 68277576, 15: 89008982,
    16: 77535595, 17: 77315693, 18: 72485118, 19: 65359469, 20: 55712842,
    21: 54719814, 22: 55786379, 23: 66927488, 24: 45198229, 25: 48204775,
    26: 47786716,
}

TRAIT_GROUP = {
    "TBXT":                    ("Tail & morphology", U.RED),
    "HMGA2\u2013MSRB3":        ("Tail & morphology", U.RED),
    "SLC45A2":                 ("Coat color",        U.BLUE),
    "EDN3":                    ("Coat color",        U.BLUE),
    "BNC2":                    ("Coat color",        U.BLUE),
    "LYST":                    ("Coat color",        U.BLUE),
    "SPIRE2\u2013MC1R":        ("Coat color",        U.BLUE),
    "B4GALNT2\u2013IGF2BP1":   ("Reproduction",      "#C68B00"),
    "DIO2\u2013TSHR":          ("Reproduction",      "#C68B00"),
    "ZFAT":                    ("Growth & wool",     U.GREEN),
    "EXT2\u2013ALX4":          ("Growth & wool",     U.GREEN),
    "FGF7\u2013FBN1":          ("Growth & wool",     U.GREEN),
    "PPARGC1A":                ("Growth & wool",     U.GREEN),
    "IGFBP4":                  ("Growth & wool",     U.GREEN),
    "RXFP2":                   ("Horn",              U.PURPLE),
    "DUSP27":                  ("Other",             "#718096"),
}


def load_fig4_data() -> dict:
    p50 = pd.read_csv(U.IN_DIR / "fig4a_50k.tsv", sep="\t")
    f4b = pd.read_csv(U.IN_DIR / "fig4b_16x44.tsv", sep="\t")
    l16 = pd.read_csv(U.IN_DIR / "fig4_loci16.tsv", sep="\t")
    m60 = pd.read_csv(U.IN_DIR / "fig4_members60.tsv", sep="\t")
    bdict = pd.read_csv(U.IN_DIR / "breed_dict_ch2.tsv", sep="\t")
    bdict["Breeding_system"] = bdict["display_group_order"].map(U.system_from_group)

    ef = pd.read_csv(U.IN_DIR / "fig4c_elements.tsv", sep="\t")
    eq = pd.read_csv(U.IN_DIR / "fig4c_qtldb.tsv", sep="\t")
    eg = pd.read_csv(U.IN_DIR / "fig4c_gtex.tsv", sep="\t")
    mp = pd.read_csv(U.IN_DIR / "fig4d_meta.tsv", sep="\t")
    arch = pd.read_csv(U.IN_DIR / "fig4e_arch44.tsv", sep="\t")
    roh_all = pd.read_csv(U.IN_DIR / "fig7_roh_classes.tsv", sep="\t", low_memory=False)
    roh_b = roh_all[roh_all["record_level"] == "breed_summary"].copy()
    div = pd.read_csv(U.IN_DIR / "div_44.tsv", sep="\t")

    arch_m = (
        bdict[["Breed", "Breed_code", "N", "display_group_order", "Breeding_system"]]
        .merge(arch[["Breed", "N50"]], on="Breed", how="left")
        .merge(roh_b[["Breed", "mean_FROH_total"]], on="Breed", how="left")
        .merge(div[["Breed", "nearest_Hudson_FST"]], on="Breed", how="left")
    )
    return {
        "p50": p50, "f4b": f4b, "l16": l16, "m60": m60, "bdict": bdict,
        "ef": ef, "eq": eq, "eg": eg, "mp": mp, "arch": arch_m,
    }


def draw_panel_a(ax: plt.Axes, data: dict) -> None:
    p50 = data["p50"].copy()
    l16 = data["l16"].copy()
    m60 = data["m60"].copy()

    offsets, centers = {}, {}
    cur, gap = 0.0, 12_000_000.0
    for c in range(1, 27):
        offsets[c] = cur
        centers[c] = cur + CHR_LEN_V1[c] / 2.0
        cur += CHR_LEN_V1[c] + gap
    total_x = cur - gap

    p50["x_cum"] = p50["chromosome"].map(offsets) + p50["position"]
    lead_set = set(l16["lead_snp"].astype(str))
    m60_set = set(m60["snp_id"].astype(str))
    nonlead_set = m60_set - lead_set

    bg = p50[~p50["snp_id"].isin(m60_set)]
    odd = bg[bg["chromosome"] % 2 == 1]
    evn = bg[bg["chromosome"] % 2 == 0]
    nl = p50[p50["snp_id"].isin(nonlead_set)]
    ld = p50[p50["snp_id"].isin(lead_set)].merge(
        l16[["lead_snp", "display_label", "display_order"]],
        left_on="snp_id", right_on="lead_snp",
    )
    ld["short"] = ld["display_label"].map(U.clean_locus_name)

    ax.set_axisbelow(True)
    ax.grid(axis="y", color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.scatter(odd["x_cum"], odd["global_macro_mean_abs_shap"], s=1.1, color=U.BLUE, alpha=0.58, edgecolors="none", rasterized=True, zorder=2)
    ax.scatter(evn["x_cum"], evn["global_macro_mean_abs_shap"], s=1.1, color=U.LIGHTBLUE, alpha=0.58, edgecolors="none", rasterized=True, zorder=2)
    ax.scatter(nl["x_cum"], nl["global_macro_mean_abs_shap"], s=10, color=U.CORAL, edgecolors="none", alpha=0.90, zorder=4, label="Region member SNPs (44)")
    ax.scatter(ld["x_cum"], ld["global_macro_mean_abs_shap"], s=22, color=U.RED, edgecolors="white", linewidths=0.35, zorder=5, label="Lead SNPs (16)")

    thr_top1 = float(p50.loc[p50["global_rank"] == 500, "global_macro_mean_abs_shap"].iloc[0])
    ax.axhline(thr_top1, color="#555555", ls="--", lw=0.70, zorder=3)
    # Place Top 1% label cleanly in open Chr 18-22 whitespace, far from Chr 25 LYST
    ax.text(centers[20], thr_top1 + 0.00011, f"Top 1% ({thr_top1:.6f})", ha="center", va="bottom",
            fontsize=5.5, color="#444444", bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85), zorder=5)

    ymax = float(ld["global_macro_mean_abs_shap"].max())
    custom_pos = {
        "DUSP27":                  ( 0.015, ymax * 0.80, "left"),
        "BNC2":                    (-0.014, ymax * 0.67, "center"),
        "HMGA2\u2013MSRB3":        ( 0.000, ymax * 0.63, "center"),
        "PPARGC1A":                (-0.016, ymax * 0.60, "right"),
        "FGF7\u2013FBN1":          (-0.006, ymax * 0.80, "right"),
        "DIO2\u2013TSHR":          ( 0.012, ymax * 0.50, "left"),
        "TBXT":                    ( 0.016, ymax * 0.98, "left"),
        "ZFAT":                    ( 0.015, ymax * 0.74, "left"),
        "RXFP2":                   ( 0.014, ymax * 0.59, "left"),
        "IGFBP4":                  ( 0.012, ymax * 0.49, "left"),
        "B4GALNT2\u2013IGF2BP1":   ( 0.018, ymax * 0.86, "left"),
        "EDN3":                    ( 0.012, ymax * 0.70, "left"),
        "SPIRE2\u2013MC1R":        ( 0.012, ymax * 0.55, "left"),
        "EXT2\u2013ALX4":          ( 0.016, ymax * 0.66, "left"),
        "SLC45A2":                 ( 0.020, ymax * 0.92, "left"),
        "LYST":                    (-0.014, ymax * 0.74, "right"),
    }
    for r in ld.itertuples(index=False):
        dx_f, y_t, ha = custom_pos[r.short]
        xt = min(max(r.x_cum + dx_f * total_x, total_x * 0.03), total_x * 0.97)
        ax.annotate(
            U.fmt_gene(r.short),
            xy=(r.x_cum, r.global_macro_mean_abs_shap),
            xytext=(xt, y_t),
            ha=ha, va="center", fontsize=5.35, fontweight="bold", color="#1A1A1A",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.45, shrinkA=1.0, shrinkB=2.2),
            zorder=6,
        )

    ax.set_xlim(-total_x * 0.012, total_x * 1.01)
    ax.set_ylim(0, ymax * 1.14)
    ax.set_xticks([centers[c] for c in range(1, 27)])
    xlabels = [str(c) if c <= 20 or c % 2 == 1 else f"\n{c}" for c in range(1, 27)]
    ax.set_xticklabels(xlabels, fontsize=5.7)
    ax.tick_params(axis="x", length=1.8, pad=1.8)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_xlabel("Autosome (Oar_rambouillet_v1.0)", fontsize=7.1, labelpad=2.0)
    ax.set_ylabel("Single-SNP breed-balanced\nmean |SHAP|", fontsize=7.0, labelpad=2.5)
    ax.legend(loc="upper right", bbox_to_anchor=(0.996, 0.995), ncol=2, frameon=True,
              facecolor="white", edgecolor="#DDDDDD", fontsize=5.8, handletextpad=0.3, columnspacing=0.8)


def draw_panel_b(ax: plt.Axes, data: dict, fig: plt.Figure) -> None:
    f4b = data["f4b"].copy()
    l16 = data["l16"].sort_values("display_order").reset_index(drop=True)
    bdict = data["bdict"].sort_values(["display_group_order", "Breed_code"]).reset_index(drop=True)

    loci_orig = list(l16["display_label"])
    loci_clean = [U.clean_locus_name(x) for x in loci_orig]
    loci_tex = [U.fmt_gene(x) for x in loci_clean]
    breeds = list(bdict["Breed"])
    codes = list(bdict["Breed_code"])
    groups = list(bdict["display_group_order"].astype(int))

    piv_abs = f4b.pivot(index="display_label", columns="breed", values="mean_abs_locus_SHAP").loc[loci_orig, breeds]
    piv_sgn = f4b.pivot(index="display_label", columns="breed", values="mean_signed_locus_SHAP").loc[loci_orig, breeds]

    abs_vals = piv_abs.to_numpy(dtype=float)
    sgn_vals = piv_sgn.to_numpy(dtype=float)
    abs_cap = float(np.percentile(abs_vals, 98))
    sgn_cap = float(np.percentile(np.abs(sgn_vals), 98))

    cmap = LinearSegmentedColormap.from_list("shap_div", [U.BLUE, "#F7F7F7", U.RED])
    norm = TwoSlopeNorm(vmin=-sgn_cap, vcenter=0.0, vmax=sgn_cap)

    ax.set_axisbelow(True)
    for y in range(16):
        ax.axhline(y, color="#F0F0F0", lw=0.4, zorder=0)
    for i in range(1, 44):
        if groups[i] != groups[i - 1]:
            ax.axvline(i - 0.5, color="#BBBBBB", lw=0.6, zorder=1)

    # Top G1-G12 color strip with unified saturated final palette & generous G12 clearance
    start = 0
    while start < 44:
        g = groups[start]
        end = start
        while end + 1 < 44 and groups[end + 1] == g:
            end += 1
        col = U.GROUP_COLORS[g]
        tcol = U.GROUP_TEXT_COLORS[g]
        rect = Rectangle((start - 0.48, -1.32), (end - start + 0.96), 0.72, facecolor=col, edgecolor="white", lw=0.45, zorder=2, clip_on=False)
        ax.add_patch(rect)
        ax.text((start + end) / 2.0, -0.96, f"G{g}", ha="center", va="center",
                fontsize=4.85 if g >= 10 else 5.15, fontweight="bold", color=tcol, zorder=3)
        start = end + 1

    # Left trait-category strip
    for y, lc in enumerate(loci_clean):
        _, tcol = TRAIT_GROUP[lc]
        ax.add_patch(Rectangle((-1.32, y - 0.42), 0.66, 0.84, facecolor=tcol, edgecolor="none", zorder=2, clip_on=False))

    xs, ys, szs, cls = [], [], [], []
    for y in range(16):
        for x in range(44):
            a = min(abs_vals[y, x], abs_cap)
            s_val = np.clip(sgn_vals[y, x], -sgn_cap, sgn_cap)
            xs.append(x); ys.append(y)
            szs.append(2.5 + 64.0 * (a / abs_cap))
            cls.append(s_val)

    sc = ax.scatter(xs, ys, s=szs, c=cls, cmap=cmap, norm=norm, edgecolors="#555555", linewidths=0.22, zorder=4)

    ax.set_xlim(-1.45, 43.75)
    ax.set_ylim(15.6, -1.42)
    ax.set_yticks(range(16))
    ax.set_yticklabels(loci_tex, fontsize=5.8)
    ax.set_xticks(range(44))
    ax.set_xticklabels(codes, rotation=90, fontsize=5.35)
    ax.tick_params(axis="both", length=0, pad=2.0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.005, pos.y0 - 0.044, 0.20, 0.0075])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.2, length=1.6, pad=1.0)
    cb.set_label("Region-level summed signed SHAP", fontsize=5.5, labelpad=1.2)

    leg_h = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#999999", markeredgecolor="#555555", markersize=2.6, label="Region |SHAP|: low"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#999999", markeredgecolor="#555555", markersize=6.0, label=f"high (\u2265{abs_cap:.2f})"),
        Patch(facecolor=U.RED, label="Tail & morphology"),
        Patch(facecolor=U.BLUE, label="Coat color"),
        Patch(facecolor="#C68B00", label="Reproduction"),
        Patch(facecolor=U.GREEN, label="Growth & wool"),
        Patch(facecolor=U.PURPLE, label="Horn"),
        Patch(facecolor="#718096", label="Other"),
    ]
    fig.legend(
        handles=leg_h, loc="upper left", bbox_to_anchor=(pos.x0 + 0.232, pos.y0 - 0.032),
        ncol=4, frameon=False, fontsize=5.25,
        handletextpad=0.30, columnspacing=0.65, labelspacing=0.22,
    )


def draw_panel_c(axes: tuple[plt.Axes, plt.Axes, plt.Axes], data: dict) -> None:
    ax1, ax2, ax3 = axes
    ef, eq, eg = data["ef"], data["eq"], data["eg"]

    # --- C1: RefSeq Top 1% ---
    order1 = ["CDS", "UTR", "Downstream_5kb", "Intron", "Promoter_5kb", "Intergenic"]
    lbl1 = ["CDS", "UTR", "Downstream 5 kb", "Intron", "Promoter 5 kb", "Intergenic"]
    sub1 = ef[ef["shap_tier"] == "Top_1pct"].set_index("functional_element").loc[order1]
    y1 = np.arange(len(order1))
    vals1 = sub1["maf_matched_fold_enrichment"].to_numpy()
    fdr1 = sub1["perm_fdr_bh"].to_numpy()
    cols1 = [U.RED if (f < 0.05 and v > 1.0) else (U.BLUE if (f < 0.05 and v < 1.0) else "#C6CCD4") for v, f in zip(vals1, fdr1)]

    ax1.set_axisbelow(True)
    ax1.grid(axis="x", color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax1.axvline(1.0, color="#666666", ls="--", lw=0.7, zorder=1)
    ax1.barh(y1, vals1, height=0.62, color=cols1, zorder=3)
    for yi, v, f in zip(y1, vals1, fdr1):
        star = "*" if f < 0.05 else ""
        ax1.text(v + 0.06, yi, f"{v:.2f}\u00d7{star}", va="center", ha="left", fontsize=5.5,
                 fontweight="bold" if f < 0.05 else "normal", color="#222222")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(lbl1, fontsize=5.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 3.45)
    ax1.set_xticks([0, 1, 2, 3])
    ax1.tick_params(axis="x", labelsize=6.0)
    ax1.set_xlabel("MAF-matched fold enrichment", fontsize=6.4)
    ax1.set_title("RefSeq elements (Top 1%)", fontsize=6.9, fontweight="bold", loc="left", pad=3.5)

    # --- C2: SheepQTLdb Top 5% (ALL FDR < 0.05 enriched bars unified RED, incl. Wool / coat!) ---
    order2 = ["Horn_Morphology", "Tail_Fat", "Reproduction", "Wool_Coat", "Growth_BodySize", "Milk_Meat", "Health_Immunity"]
    lbl2 = ["Horn / morph.", "Tail / fat", "Reproduction", "Wool / coat", "Growth / size", "Milk / meat", "Health / imm."]
    s250 = eq[(eq["shap_tier"] == "Top_5pct") & (eq["window_resolution"] == "flank_250kb")].set_index("trait_category").loc[order2]
    s25 = eq[(eq["shap_tier"] == "Top_5pct") & (eq["window_resolution"] == "flank_25kb")].set_index("trait_category").loc[order2]
    y2 = np.arange(len(order2))
    v250 = s250["maf_matched_fold_enrichment"].to_numpy()
    f250 = s250["perm_fdr_bh_6cat"].to_numpy()
    cols2 = [U.RED if (pd.notna(f) and f < 0.05) else "#C6CCD4" for f in f250]

    ax2.set_axisbelow(True)
    ax2.grid(axis="x", color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax2.axvline(1.0, color="#666666", ls="--", lw=0.7, zorder=1)
    ax2.barh(y2, v250, height=0.62, color=cols2, zorder=3)
    for yi, v, f in zip(y2, v250, f250):
        star = "**" if (pd.notna(f) and f < 0.01) else ("*" if (pd.notna(f) and f < 0.05) else "")
        # Place Horn/Tail bar value cleanly above/right away from the gold dotted connector
        if yi in (0, 1):
            ax2.text(v + 0.06, yi - 0.24, f"{v:.2f}\u00d7{star}", va="bottom", ha="left", fontsize=5.2, fontweight="bold", color="#222222", zorder=6)
        else:
            ax2.text(v + 0.07, yi, f"{v:.2f}\u00d7{star}", va="center", ha="left", fontsize=5.5, fontweight="bold" if star else "normal", color="#222222")

    for yi, cat in [(0, "Horn_Morphology"), (1, "Tail_Fat")]:
        v25 = float(s25.loc[cat, "maf_matched_fold_enrichment"])
        ax2.plot([v250[yi], v25], [yi, yi], color=U.GOLD, ls=":", lw=0.95, zorder=4)
        ax2.scatter([v25], [yi], s=26, marker="D", color=U.GOLD, edgecolors="#8C5800", linewidths=0.55, zorder=5)
        ax2.text(v25 - 0.06, yi + 0.36, f"{v25:.2f}\u00d7", ha="right", va="top", fontsize=5.2, fontweight="bold", color="#9C6200")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbl2, fontsize=5.9)
    ax2.set_ylim(7.2, -0.75)
    ax2.set_xlim(0, 4.95)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.tick_params(axis="x", labelsize=6.0)
    ax2.set_xlabel("MAF-matched fold enrichment", fontsize=6.4)
    ax2.set_title("SheepQTLdb (Top 5%, \u00b1250 / \u00b125 kb)", fontsize=6.9, fontweight="bold", loc="left", pad=3.5)

    leg2 = [
        Patch(facecolor=U.RED, label="\u00b1250 kb (*FDR<0.05, **<0.01)"),
        Line2D([0], [0], marker="D", ls=":", color=U.GOLD, markerfacecolor=U.GOLD, markeredgecolor="#8C5800", markersize=3.8, label="\u00b125 kb peak (**FDR<0.01)"),
    ]
    ax2.legend(handles=leg2, loc="lower right", bbox_to_anchor=(1.00, 0.01), frameon=True, facecolor="white",
               edgecolor="#DDDDDD", fontsize=4.35, handlelength=1.1, handletextpad=0.22, borderpad=0.18)

    # --- C3: SheepGTEx cis-eQTL (+-25 kb) ---
    sub_g1 = eg[(eg["qtl_dataset"] == "independent_cis_eQTL") & (eg["overlap_mode"] == "window_25kb") & (eg["shap_tier"] == "Top_1pct")].set_index("tissue")
    sub_g5 = eg[(eg["qtl_dataset"] == "independent_cis_eQTL") & (eg["overlap_mode"] == "window_25kb") & (eg["shap_tier"] == "Top_5pct")].set_index("tissue")

    t_top1 = ["Tail_adipose", "Liver", "Kidney", "Uterus", "Longissimus_muscle", "Muscle"]
    t_top5 = ["Skin", "Ovary"]
    lbl3 = ["Tail adipose", "Liver", "Kidney", "Uterus", "Longissimus muscle", "Muscle", "Skin (Top 5%)", "Ovary (Top 5%)"]
    vals3 = [float(sub_g1.loc[t, "maf_matched_fold_enrichment"]) for t in t_top1] + [float(sub_g5.loc[t, "maf_matched_fold_enrichment"]) for t in t_top5]
    fdr3 = [float(sub_g1.loc[t, "perm_fdr_bh_tissues"]) for t in t_top1] + [float(sub_g5.loc[t, "perm_fdr_bh_tissues"]) for t in t_top5]
    assert all(f < 0.05 for f in fdr3)
    cols3 = [U.RED] * 6 + [U.BLUE] * 2
    y3 = np.arange(len(lbl3))

    ax3.set_axisbelow(True)
    ax3.grid(axis="x", color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax3.axvline(1.0, color="#666666", ls="--", lw=0.7, zorder=1)
    ax3.axhline(5.5, color="#BBBBBB", ls=":", lw=0.7, zorder=1)
    ax3.barh(y3, vals3, height=0.62, color=cols3, zorder=3)
    for yi, v, f in zip(y3, vals3, fdr3):
        star = "**" if f < 0.01 else "*"
        ax3.text(v + 0.04, yi, f"{v:.2f}\u00d7{star}", va="center", ha="left", fontsize=5.4, fontweight="bold", color="#222222")

    ax3.set_yticks(y3)
    ax3.set_yticklabels(lbl3, fontsize=5.65)
    ax3.set_ylim(9.4, -0.6)
    ax3.set_xlim(0, 2.10)
    ax3.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax3.tick_params(axis="x", labelsize=6.0)
    ax3.set_xlabel("MAF-matched fold enrichment", fontsize=6.4)
    ax3.set_title("SheepGTEx cis-eQTL (\u00b125 kb)", fontsize=6.9, fontweight="bold", loc="left", pad=3.5)
    leg3 = [Patch(facecolor=U.RED, label="Top 1% (FDR < 0.05)"), Patch(facecolor=U.BLUE, label="Top 5% peak (FDR < 0.01)")]
    ax3.legend(handles=leg3, loc="lower right", bbox_to_anchor=(0.995, 0.01), frameon=True, facecolor="white",
               edgecolor="#DDDDDD", fontsize=4.75, handletextpad=0.28, borderpad=0.22)


def draw_panel_d(ax: plt.Axes, data: dict) -> None:
    mp = data["mp"]
    sub = mp[mp["profile_track"] == "pi_tajimad_500kb"].sort_values("offset_kb")
    x = sub["offset_kb"].to_numpy(dtype=float)
    ln_m = sub["contrast_mean"].to_numpy(dtype=float)
    ln_se = sub["contrast_se"].to_numpy(dtype=float)
    dt_m = sub["delta_tajimaD_mean"].to_numpy(dtype=float)
    dt_se = sub["delta_tajimaD_se"].to_numpy(dtype=float)

    ax.set_axisbelow(True)
    ax.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    ax.axvline(0, color="#888888", ls=":", lw=0.7, zorder=1)
    ax.axhline(0, color="#CCCCCC", ls="-", lw=0.5, zorder=1)

    l1 = ax.plot(x, ln_m, color=U.RED, lw=1.3, zorder=4, label=r"$\ln(\pi_{\mathrm{other}} / \pi_{\mathrm{target}})$")
    ax.fill_between(x, ln_m - ln_se, ln_m + ln_se, color=U.RED, alpha=0.16, lw=0, zorder=2)
    ax.set_xlim(-515, 515)
    ax.set_ylim(-0.08, 0.80)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xticks([-500, -250, 0, 250, 500])
    ax.tick_params(axis="x", labelsize=6.2)
    ax.tick_params(axis="y", colors=U.RED, labelsize=6.2)
    ax.set_xlabel("Distance from lead SNP (kb)", fontsize=6.6, labelpad=2.0)
    ax.set_ylabel(r"$\ln(\pi_{\mathrm{other}} / \pi_{\mathrm{target}})$ (mean $\pm$ SE)", color=U.RED, fontsize=6.6, labelpad=2.0)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(U.BLUE)
    ax_r.spines["right"].set_linewidth(0.55)
    l2 = ax_r.plot(x, dt_m, color=U.BLUE, ls="--", lw=1.2, zorder=5, label=r"$\Delta$Tajima's $D$")
    ax_r.fill_between(x, dt_m - dt_se, dt_m + dt_se, color=U.BLUE, alpha=0.13, lw=0, zorder=2)
    ax_r.set_ylim(-1.60, 0.65)
    ax_r.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5])
    ax_r.tick_params(axis="y", colors=U.BLUE, labelsize=6.2)
    ax_r.set_ylabel(r"$\Delta$Tajima's $D$ (mean $\pm$ SE)", color=U.BLUE, fontsize=6.6, labelpad=2.0)

    txt = (
        r"$\ln(\pi_{\mathrm{other}}/\pi_{\mathrm{target}})$: $P = 0.0012$" + "\n"
        r"$\Delta$Tajima's $D$: $P = 1.0\times 10^{-4}$"
    )
    ax.text(
        0.025, 0.975, txt, transform=ax.transAxes, ha="left", va="top",
        fontsize=5.5, color="#222222",
        bbox=dict(facecolor="white", edgecolor="#CCCCCC", lw=0.5, boxstyle="round,pad=0.25", alpha=0.94),
        zorder=7,
    )
    ax.legend(l1 + l2, [r"$\ln(\pi_{\mathrm{other}}/\pi_{\mathrm{target}})$", r"$\Delta$Tajima's $D$"],
              loc="lower right", bbox_to_anchor=(0.99, 0.02), frameon=True, facecolor="white", edgecolor="#DDDDDD",
              fontsize=5.4, handlelength=1.4, handletextpad=0.35)


def draw_panel_e(axes: tuple[plt.Axes, plt.Axes], data: dict) -> None:
    ax_l, ax_r = axes
    df = data["arch"].copy()
    df["N50_k"] = df["N50"] / 1000.0
    df["FROH_pct"] = df["mean_FROH_total"] * 100.0

    # --- E1: N50 by breeding system (full names + standard half-up 2,065!) ---
    sys_order = ["Specialized_commercial", "Chinese_cultivated", "Local"]
    sys_lbls = ["Commercial\n(16)", "Cultivated\n(4)", "Local\n(24)"]
    groups_n50 = [df.loc[df["Breeding_system"] == r, "N50_k"].to_numpy() for r in sys_order]
    _, p_kw = kruskal(*groups_n50)
    _, p_mwu = mannwhitneyu(groups_n50[0], groups_n50[2], alternative="two-sided")

    ax_l.set_axisbelow(True)
    ax_l.grid(axis="y", color=U.GRID_COLOR, lw=0.45, zorder=0)
    bp = ax_l.boxplot(
        groups_n50, positions=[0, 1, 2], widths=0.46, patch_artist=True, showfliers=False,
        medianprops=dict(color="#111111", lw=1.2),
        whiskerprops=dict(color="#555555", lw=0.75),
        capprops=dict(color="#555555", lw=0.75),
        boxprops=dict(lw=0.7),
    )
    rng = np.random.default_rng(20261209)
    for i, (r, vals) in enumerate(zip(sys_order, groups_n50)):
        col = U.SYSTEM_COLORS[r]
        bp["boxes"][i].set_facecolor(col)
        bp["boxes"][i].set_alpha(0.24)
        bp["boxes"][i].set_edgecolor(col)
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_l.scatter(np.full_like(vals, i) + jit, vals, s=16, color=col, marker=U.SYSTEM_MARKERS[r],
                     edgecolors="white", linewidths=0.35, alpha=0.92, zorder=4)
        med_snps = float(np.median(df.loc[df["Breeding_system"] == r, "N50"].to_numpy()))
        med_str = U.fmt_half_up(med_snps, 0)
        if r == "Chinese_cultivated":
            assert med_str == "2,065", f"Expected 2,065, got {med_str}"
        ax_l.text(i, -0.35, med_str, ha="center", va="top", fontsize=5.15, fontweight="bold", color=col)

    ax_l.plot([0, 0, 2, 2], [4.62, 4.78, 4.78, 4.62], color="#333333", lw=0.7, zorder=5)
    ax_l.text(1.0, 4.86, rf"MWU $P$ = {p_mwu:.4f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#222222")
    ax_l.text(1.0, 5.42, rf"KW $P$ = {p_kw:.4f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#222222")

    ax_l.set_xlim(-0.58, 2.58)
    ax_l.set_ylim(-0.74, 6.00)
    ax_l.set_yticks([0, 1, 2, 3, 4])
    ax_l.set_xticks([0, 1, 2])
    ax_l.set_xticklabels(sys_lbls, fontsize=4.95)
    ax_l.tick_params(axis="y", labelsize=6.1)
    ax_l.set_ylabel(r"$N_{50}$ (thousand SNPs)", fontsize=6.5, labelpad=2.0)
    ax_l.set_title(r"$N_{50}$ by breeding system", fontsize=6.8, fontweight="bold", loc="left", pad=4.0)

    # --- E2: N50 vs FROH (%) (nearest FST removed -> Fig. S5B; labels clear of trend line) ---
    ax_r.set_axisbelow(True)
    ax_r.grid(True, color=U.GRID_COLOR, lw=0.45, zorder=0)
    for r in sys_order:
        sub = df[df["Breeding_system"] == r]
        sz = 14.0 + 82.0 * np.sqrt(np.clip(sub["nearest_Hudson_FST"].to_numpy(), 0.002, 0.25))
        ax_r.scatter(sub["FROH_pct"], sub["N50_k"], s=sz, color=U.SYSTEM_COLORS[r], marker=U.SYSTEM_MARKERS[r],
                     edgecolors="white", linewidths=0.35, alpha=0.88, zorder=4)

    lx = np.log10(df["FROH_pct"].to_numpy())
    slope, intercept = np.polyfit(lx, df["N50_k"].to_numpy(), 1)
    xs_fit = np.geomspace(df["FROH_pct"].min() * 0.9, df["FROH_pct"].max() * 1.05, 80)
    ax_r.plot(xs_fit, slope * np.log10(xs_fit) + intercept, color="#444444", ls="--", lw=0.85, zorder=3)

    # Carefully placed HUS / OUL / TAN labels clear of dashed trend line
    rep_offsets = {
        "HUS": ( 0.12,  0.14, "left"),
        "OUL": (-0.12, -0.34, "right"),
        "TAN": (-0.14, -0.36, "right"),
        "DMA": ( 0.08,  0.30, "left"),
        "SAM": (-0.06,  0.34, "right"),
        "DME": ( 0.04,  0.44, "left"),
        "CBL": ( 0.08, -0.24, "left"),
    }
    bmap = df.set_index("Breed_code")
    for code, (dlx, dy, ha) in rep_offsets.items():
        xv, yv = float(bmap.loc[code, "FROH_pct"]), float(bmap.loc[code, "N50_k"])
        xt = xv * (10 ** dlx)
        yt = yv + dy
        ax_r.annotate(code, xy=(xv, yv), xytext=(xt, yt), ha=ha, va="center",
                      fontsize=5.2, fontweight="bold", color="#222222",
                      arrowprops=dict(arrowstyle="-", color="#888888", lw=0.45, shrinkA=1.0, shrinkB=2.0), zorder=6)

    ax_r.set_xscale("log")
    ax_r.set_xlim(0.24, 21.0)
    ax_r.set_ylim(0.0, 5.15)
    ax_r.set_xticks([0.5, 1, 2, 5, 10])
    ax_r.set_xticklabels(["0.5", "1", "2", "5", "10"], fontsize=6.0)
    ax_r.set_yticks([0, 1, 2, 3, 4, 5])
    ax_r.tick_params(axis="y", labelsize=6.1)
    ax_r.set_xlabel(r"Breed mean $F_{\mathrm{ROH}}$ (%)", fontsize=6.5, labelpad=2.0)
    ax_r.set_ylabel(r"$N_{50}$ (thousand SNPs)", fontsize=6.5, labelpad=2.0)
    ax_r.set_title(r"$N_{50}$ vs genomic inbreeding", fontsize=6.8, fontweight="bold", loc="left", pad=4.0)

    p_txt = r"Partial $\rho = -0.5767$" + "\n" + r"$P = 4.17\times 10^{-5}$"
    ax_r.text(
        0.975, 0.975, p_txt, transform=ax_r.transAxes, ha="right", va="top",
        fontsize=5.35, color="#222222",
        bbox=dict(facecolor="white", edgecolor="#CCCCCC", lw=0.5, boxstyle="round,pad=0.22", alpha=0.94),
        zorder=7,
    )


def main() -> None:
    U.setup_rcparams()
    data = load_fig4_data()

    fig = plt.figure(figsize=(U.FIG_WIDTH_MM * U.MM_TO_IN, 282.0 * U.MM_TO_IN))
    gs_main = fig.add_gridspec(
        5, 1, height_ratios=[0.95, 1.50, 0.24, 1.02, 0.98],
        left=0.118, right=0.982, top=0.975, bottom=0.042, hspace=0.31,
    )

    ax_a = fig.add_subplot(gs_main[0])
    ax_b = fig.add_subplot(gs_main[1])
    gs_c = gs_main[3].subgridspec(1, 3, width_ratios=[0.96, 1.12, 1.12], wspace=0.56)
    ax_c1, ax_c2, ax_c3 = fig.add_subplot(gs_c[0]), fig.add_subplot(gs_c[1]), fig.add_subplot(gs_c[2])
    gs_de = gs_main[4].subgridspec(1, 3, width_ratios=[1.05, 0.79, 0.98], wspace=0.46)
    ax_d, ax_e1, ax_e2 = fig.add_subplot(gs_de[0]), fig.add_subplot(gs_de[1]), fig.add_subplot(gs_de[2])

    draw_panel_a(ax_a, data)
    draw_panel_b(ax_b, data, fig)
    draw_panel_c((ax_c1, ax_c2, ax_c3), data)
    draw_panel_d(ax_d, data)
    draw_panel_e((ax_e1, ax_e2), data)

    U.add_panel_label(fig, ax_a,  "A", dx=-0.105, dy=0.008, fontsize=10.5)
    U.add_panel_label(fig, ax_b,  "B", dx=-0.105, dy=0.008, fontsize=10.5)
    U.add_panel_label(fig, ax_c1, "C", dx=-0.105, dy=0.008, fontsize=10.5)
    U.add_panel_label(fig, ax_d,  "D", dx=-0.105, dy=0.008, fontsize=10.5)
    U.add_panel_label(fig, ax_e1, "E", dx=-0.046, dy=0.008, fontsize=10.5)

    outside = U.check_text_bounds(fig)
    print(f"Fig. 4 final outside_canvas_text: {outside}")
    assert len(outside) == 0, f"Fig. 4 text outside canvas: {outside}"

    U.save_figure(fig, "Fig4_genomic_attribution_and_architecture", dpi=600)
    plt.close(fig)
    print("Fig. 4 final complete!")


if __name__ == "__main__":
    main()
