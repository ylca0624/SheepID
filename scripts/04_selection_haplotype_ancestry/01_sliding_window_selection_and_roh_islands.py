#!/usr/bin/env python3
"""Module 2: Native Oar_rambouillet_v1.0 genome-wide selection sweeps (pi, Tajima's D)
and PLINK 1.9 (--sheep --homozyg) ROH & F_ROH analysis for Fig.4D and Fig.4E.
"""
from __future__ import annotations

import json
import struct
import os
from pathlib import Path

import numpy as np
import pandas as pd
from bed_reader import open_bed
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests

WDIR = Path(os.environ.get("WORK_DIR", "./outputs/04_selection_haplotype_ancestry"))
INP = WDIR / "inputs"
REFS = WDIR / "refs"
PI_DIR = WDIR / "work/pi_tajimad_50k_25k"
ROH_DIR = WDIR / "work/roh_26chr"
OUT = WDIR / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

BFILE = Path(os.environ.get("BFILE", "./outputs/01_qc_structure_roh/01_qc/sheep1289_baseline"))

REC_DTYPE = np.dtype([
    ("pi_bp", "<f4"),
    ("tajima_d", "<f4"),
    ("S", "<u4"),
    ("n_obs", "<u4"),
])


def load_autosome_lengths(report_path: Path) -> dict[int, int]:
    lengths = {}
    with report_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 9 and parts[1].strip() == "assembled-molecule" and parts[2].strip().isdigit():
                c = int(parts[2].strip())
                if 1 <= c <= 26:
                    lengths[c] = int(parts[8].strip())
    assert len(lengths) == 26
    return lengths


def load_chr_pi_bin(chr_num: int) -> tuple[np.ndarray, int, int]:
    p = PI_DIR / f"chr{chr_num}_win50k_step25k.bin"
    with p.open("rb") as f:
        hdr = struct.unpack("<4I", f.read(16))
        c, n_wins, n_breeds, win_bp = hdr
        assert c == chr_num
        arr = np.frombuffer(f.read(), dtype=REC_DTYPE).reshape((n_wins, n_breeds))
    return arr, n_wins, win_bp


def cross_validate_cpp_on_chr26(breeds: list[str], meta_df: pd.DataFrame) -> dict[str, float]:
    """Independent Python verification of C++ pi and Tajima's D on chr26 window w=100."""
    arr26, _, win_bp = load_chr_pi_bin(26)
    step_bp = 25000
    w = 100
    w_start = w * step_bp + 1
    w_end = w * step_bp + win_bp

    bim = pd.read_csv(f"{BFILE}.bim", sep="\t", header=None, names=["chr", "sid", "cm", "pos", "a1", "a2"])
    mask_snp = (bim["chr"] == 26) & (bim["pos"] >= w_start) & (bim["pos"] <= w_end)
    snp_idx = np.where(mask_snp.to_numpy())[0]

    bed = open_bed(str(BFILE) + ".bed")
    iids = np.asarray(bed.iid, dtype=str)
    X = bed.read(index=np.s_[:, snp_idx], dtype=np.float64)  # (1289, n_snps_in_win)
    iid2b = dict(zip(meta_df["IID"].astype(str), meta_df["Breed"].astype(str)))
    y_b = np.array([iid2b[i] for i in iids])

    max_pi_diff = 0.0
    max_td_diff = 0.0
    for bname in ["Hu Sheep", "D'man Sheep", "DairyMeade Sheep"]:
        bi = breeds.index(bname)
        subX = X[y_b == bname]  # (n_ind, n_snps)
        sum_h = 0.0
        S = 0
        sum_n = 0.0
        for j in range(subX.shape[1]):
            col = subX[:, j]
            col = col[~np.isnan(col)]
            nc = 2 * len(col)
            if nc < 2:
                continue
            ac = int(round(col.sum()))
            if 0 < ac < nc:
                S += 1
                sum_h += 2.0 * ac * (nc - ac) / (nc * (nc - 1))
                sum_n += nc
        pi_py = sum_h / win_bp
        n_eff = int(round(sum_n / S))
        a1 = sum(1.0 / i for i in range(1, n_eff))
        a2 = sum(1.0 / (i * i) for i in range(1, n_eff))
        b1 = (n_eff + 1.0) / (3.0 * (n_eff - 1.0))
        b2 = 2.0 * (n_eff * n_eff + n_eff + 3.0) / (9.0 * n_eff * (n_eff - 1.0))
        c1 = b1 - 1.0 / a1
        c2 = b2 - (n_eff + 2.0) / (a1 * n_eff) + a2 / (a1 * a1)
        e1 = c1 / a1
        e2 = c2 / (a1 * a1 + a2)
        td_py = (sum_h - S / a1) / np.sqrt(e1 * S + e2 * S * (S - 1.0))

        pi_cpp = float(arr26[w, bi]["pi_bp"])
        td_cpp = float(arr26[w, bi]["tajima_d"])
        max_pi_diff = max(max_pi_diff, abs(pi_py - pi_cpp))
        max_td_diff = max(max_td_diff, abs(td_py - td_cpp))

    print(f"C++ vs Python cross-validation (chr26 win 100): max_pi_diff={max_pi_diff:.3e}, max_td_diff={max_td_diff:.3e}")
    assert max_pi_diff < 1e-6 and max_td_diff < 1e-5
    return {"chr26_win100_max_pi_diff": max_pi_diff, "chr26_win100_max_td_diff": max_td_diff}


def run_roh_summary(meta_df: pd.DataFrame, auto_len_bp: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all 26 chr ROH segments, compute individual & 44-breed F_ROH."""
    auto_len_kb = auto_len_bp / 1000.0
    hom_dfs = []
    indiv_kb = {}
    indiv_nseg = {}

    for c in range(1, 27):
        hi = pd.read_csv(ROH_DIR / f"chr{c}.hom.indiv", sep=r"\s+")
        for r in hi.itertuples():
            iid = str(r.IID)
            indiv_kb[iid] = indiv_kb.get(iid, 0.0) + float(r.KB)
            indiv_nseg[iid] = indiv_nseg.get(iid, 0) + int(r.NSEG)
        hp = ROH_DIR / f"chr{c}.hom"
        df_h = pd.read_csv(hp, sep=r"\s+")
        if len(df_h) > 0:
            hom_dfs.append(df_h[["IID", "CHR", "POS1", "POS2", "KB", "NSNP"]])

    all_hom = pd.concat(hom_dfs, ignore_index=True)
    print(f"Loaded {len(all_hom)} total autosomal ROH segments (>=500 kb) across 1,289 individuals.")

    ind_rows = []
    for r in meta_df.itertuples():
        iid = str(r.IID)
        kb = indiv_kb.get(iid, 0.0)
        nseg = indiv_nseg.get(iid, 0)
        ind_rows.append({
            "IID": iid,
            "Breed": str(r.Breed),
            "n_roh_segments": nseg,
            "total_roh_kb": kb,
            "total_roh_mb": kb / 1000.0,
            "F_ROH": kb / auto_len_kb,
        })
    ind_df = pd.DataFrame(ind_rows)
    ind_df.to_csv(OUT / "individual_FROH_1289.tsv", sep="\t", index=False)

    breed_rows = []
    for b, g in ind_df.groupby("Breed"):
        froh = g["F_ROH"].to_numpy(dtype=float)
        breed_rows.append({
            "Breed": b,
            "n_samples": len(g),
            "mean_n_roh": float(g["n_roh_segments"].mean()),
            "median_n_roh": float(g["n_roh_segments"].median()),
            "mean_total_roh_mb": float(g["total_roh_mb"].mean()),
            "mean_FROH": float(froh.mean()),
            "sd_FROH": float(froh.std(ddof=1)),
            "median_FROH": float(np.median(froh)),
            "iqr_FROH": float(np.percentile(froh, 75) - np.percentile(froh, 25)),
            "min_FROH": float(froh.min()),
            "max_FROH": float(froh.max()),
        })
    breed_froh = pd.DataFrame(breed_rows).sort_values("mean_FROH", ascending=False)
    breed_froh.to_csv(OUT / "breed_FROH_summary.tsv", sep="\t", index=False)
    print("\nTop 8 highest F_ROH breeds:")
    print(breed_froh.head(8)[["Breed", "n_samples", "mean_n_roh", "mean_total_roh_mb", "mean_FROH"]].to_string(index=False))
    print("\nBottom 6 lowest F_ROH breeds:")
    print(breed_froh.tail(6)[["Breed", "n_samples", "mean_n_roh", "mean_total_roh_mb", "mean_FROH"]].to_string(index=False))

    # Merge F_ROH into Fig4E genetic architecture summary
    f4e_path = OUT / "Fig4E_44breeds_genetic_architecture_summary.tsv"
    if f4e_path.exists():
        f4e = pd.read_csv(f4e_path, sep="\t")
        f4e = f4e.drop(columns=[c for c in ["mean_FROH", "median_FROH", "mean_total_roh_mb"] if c in f4e.columns])
        f4e = f4e.merge(breed_froh[["Breed", "mean_FROH", "median_FROH", "mean_total_roh_mb"]], on="Breed", how="left")
        f4e.to_csv(f4e_path, sep="\t", index=False)
        rho_n, p_n = spearmanr(f4e["N50"], f4e["n_samples"])
        rho_f, p_f = spearmanr(f4e["N50"], f4e["mean_FROH"])
        rho_fst, p_fst = spearmanr(f4e["N50"], f4e["nearest_Hudson_FST"])
        print(f"\nFig4E N50 correlations: vs n_samples rho={rho_n:.4f} (P={p_n:.3e}); vs mean_FROH rho={rho_f:.4f} (P={p_f:.3e}); vs nearest_FST rho={rho_fst:.4f} (P={p_fst:.3e})")

    return ind_df, breed_froh, all_hom


def run_16_loci_selection_and_roh(
    breeds: list[str],
    meta_df: pd.DataFrame,
    all_hom: pd.DataFrame,
) -> dict:
    loci16 = pd.read_csv(INP / "fig4_16_candidate_regions.tsv", sep="\t")
    f4b = pd.read_csv(INP / "fig4b_16regions_x_44breeds_shap.tsv", sep="\t")

    # Target breed = highest mean_abs_locus_SHAP breed per locus
    target_map = {}
    for loc, g in f4b.groupby("display_label"):
        top_r = g.sort_values("mean_abs_locus_SHAP", ascending=False).iloc[0]
        target_map[loc] = (str(top_r["breed"]), float(top_r["mean_abs_locus_SHAP"]), float(top_r["mean_signed_locus_SHAP"]))

    # Load all 26 chromosomes into memory (26 * ~4000 * 44 * 16B ≈ 70 MB total!)
    chr_data = {}
    for c in range(1, 27):
        arr, _, _ = load_chr_pi_bin(c)
        chr_data[c] = arr

    # Pre-index ROH by chr and breed for fast overlap queries
    iid2b = dict(zip(meta_df["IID"].astype(str), meta_df["Breed"].astype(str)))
    all_hom = all_hom.copy()
    all_hom["Breed"] = all_hom["IID"].astype(str).map(iid2b)
    breed_n = meta_df["Breed"].value_counts().to_dict()
    total_n = len(meta_df)

    hom_by_chr = {}
    for c in range(1, 27):
        sub = all_hom[all_hom["CHR"] == c]
        hom_by_chr[c] = (
            sub["POS1"].to_numpy(dtype=np.int64),
            sub["POS2"].to_numpy(dtype=np.int64),
            sub["IID"].astype(str).to_numpy(),
            sub["Breed"].astype(str).to_numpy(),
        )

    def roh_carrier_counts(chrom: int, pos_bp: int, target_breed: str) -> tuple[int, int, int, int]:
        p1, p2, iids, brs = hom_by_chr[chrom]
        ov = (p1 <= pos_bp) & (p2 >= pos_bp)
        if not ov.any():
            return 0, breed_n[target_breed], 0, total_n - breed_n[target_breed]
        hit_iids = iids[ov]
        hit_brs = brs[ov]
        # Unique individuals carrying an ROH covering pos_bp
        t_set = set(hit_iids[hit_brs == target_breed])
        o_set = set(hit_iids[hit_brs != target_breed])
        return len(t_set), breed_n[target_breed], len(o_set), total_n - breed_n[target_breed]

    step_bp = 25000
    win_bp = 50000
    eps = 1e-8

    # Build genome-wide per-breed ln(pi_other/pi_target) & delta_TajimaD arrays (for windows with >= 50 QC SNPs observed)
    # Concatenate across all 26 chromosomes
    all_pi = np.concatenate([chr_data[c]["pi_bp"].astype(np.float64) for c in range(1, 27)], axis=0)      # (W_tot, 44)
    all_td = np.concatenate([chr_data[c]["tajima_d"].astype(np.float64) for c in range(1, 27)], axis=0)   # (W_tot, 44)
    all_nobs = np.concatenate([chr_data[c]["n_obs"] for c in range(1, 27)], axis=0)                       # (W_tot, 44)
    valid_w = (all_nobs.min(axis=1) >= 20) & (all_pi.mean(axis=1) > 0)
    print(f"Genome-wide valid 50kb/25kb windows: {int(valid_w.sum())} / {len(valid_w)}")

    pi_sum_all = all_pi.sum(axis=1)  # (W_tot,)
    # For each breed bi, pi_other_mean = (pi_sum_all - pi_target) / 43
    bg_ln_pi = {}
    bg_dtd = {}
    for bi in range(len(breeds)):
        pi_t = all_pi[valid_w, bi]
        pi_o = (pi_sum_all[valid_w] - pi_t) / 43.0
        bg_ln_pi[bi] = np.log((pi_o + eps) / (pi_t + eps))
        td_t = all_td[valid_w, bi]
        td_others = np.delete(all_td[valid_w], bi, axis=1)
        td_o = np.nanmean(td_others, axis=1)
        bg_dtd[bi] = td_t - td_o

    locus_rows = []
    # Meta-profile grids:
    # pi & Tajima's D: -500 kb to +500 kb in 25 kb steps (41 points)
    # ROH: -1000 kb to +1000 kb in 50 kb steps (41 points)
    pi_offsets_kb = np.arange(-500, 501, 25, dtype=int)
    roh_offsets_kb = np.arange(-1000, 1001, 50, dtype=int)

    meta_pi_t = np.full((len(loci16), len(pi_offsets_kb)), np.nan)
    meta_pi_o = np.full((len(loci16), len(pi_offsets_kb)), np.nan)
    meta_ln_ratio = np.full((len(loci16), len(pi_offsets_kb)), np.nan)
    meta_td_t = np.full((len(loci16), len(pi_offsets_kb)), np.nan)
    meta_td_o = np.full((len(loci16), len(pi_offsets_kb)), np.nan)
    meta_dtd = np.full((len(loci16), len(pi_offsets_kb)), np.nan)

    meta_roh_t = np.full((len(loci16), len(roh_offsets_kb)), np.nan)
    meta_roh_o = np.full((len(loci16), len(roh_offsets_kb)), np.nan)

    obs_ln_pi_list = []
    obs_dtd_list = []
    obs_target_bis = []

    for li, r in enumerate(loci16.itertuples()):
        loc = r.display_label
        chrom = int(r.chromosome)
        lead_pos = int(r.lead_position)
        t_breed, t_abs_shap, t_signed_shap = target_map[loc]
        bi = breeds.index(t_breed)
        obs_target_bis.append(bi)

        arr = chr_data[chrom]
        n_wins = arr.shape[0]
        # Window centered closest to lead_pos: window w has center w*25000 + 25000
        w_center = int(round((lead_pos - 25000) / step_bp))
        w_center = max(0, min(n_wins - 1, w_center))

        # Core metrics at lead window AND +-50kb (3 overlapping windows centered at lead: [w-1, w, w+1])
        w_lo = max(0, w_center - 1)
        w_hi = min(n_wins, w_center + 2)
        pi_c_t = float(np.mean(arr[w_lo:w_hi, bi]["pi_bp"]))
        pi_c_o = float(np.mean(np.delete(arr[w_lo:w_hi]["pi_bp"], bi, axis=1)))
        ln_pi_ratio = float(np.log((pi_c_o + eps) / (pi_c_t + eps)))

        td_c_t = float(np.nanmean(arr[w_lo:w_hi, bi]["tajima_d"]))
        td_c_o = float(np.nanmean(np.delete(arr[w_lo:w_hi]["tajima_d"], bi, axis=1)))
        delta_td = float(td_c_t - td_c_o)

        obs_ln_pi_list.append(ln_pi_ratio)
        obs_dtd_list.append(delta_td)

        # Genome-wide empirical percentile in this target breed
        bg_p = bg_ln_pi[bi]
        bg_d = bg_dtd[bi]
        bg_d = bg_d[~np.isnan(bg_d)]
        pct_ln_pi = float((bg_p < ln_pi_ratio).mean() * 100.0)
        pct_dtd_neg = float((bg_d > delta_td).mean() * 100.0)  # higher = more negative Tajima's D shift

        # ROH carrier rate at lead SNP
        t_hit, t_tot, o_hit, o_tot = roh_carrier_counts(chrom, lead_pos, t_breed)
        t_rate = t_hit / t_tot
        o_rate = o_hit / o_tot
        _, roh_p_greater = fisher_exact([[t_hit, t_tot - t_hit], [o_hit, o_tot - o_hit]], alternative="greater")
        or_roh, roh_p_two = fisher_exact([[t_hit, t_tot - t_hit], [o_hit, o_tot - o_hit]], alternative="two-sided")

        locus_rows.append({
            "display_order": int(r.display_order),
            "display_label": loc,
            "chromosome": chrom,
            "lead_snp": r.lead_snp,
            "lead_position": lead_pos,
            "target_breed": t_breed,
            "target_breed_n": t_tot,
            "target_mean_abs_SHAP": t_abs_shap,
            "target_mean_signed_SHAP": t_signed_shap,
            "pi_target_core": pi_c_t,
            "pi_other43_core": pi_c_o,
            "ln_pi_other_over_target": ln_pi_ratio,
            "ln_pi_genome_percentile": pct_ln_pi,
            "tajimaD_target_core": td_c_t,
            "tajimaD_other43_core": td_c_o,
            "delta_tajimaD_target_minus_other": delta_td,
            "neg_delta_tajimaD_percentile": pct_dtd_neg,
            "roh_target_carriers": t_hit,
            "roh_target_rate": t_rate,
            "roh_other43_carriers": o_hit,
            "roh_other43_n": o_tot,
            "roh_other43_rate": o_rate,
            "roh_rate_diff": t_rate - o_rate,
            "roh_odds_ratio": float(or_roh),
            "roh_fisher_p_greater": float(roh_p_greater),
            "roh_fisher_p_two_sided": float(roh_p_two),
        })

        # Fill +-500 kb pi/TajimaD trajectory
        for oi, off_kb in enumerate(pi_offsets_kb):
            w_idx = w_center + (off_kb // 25)
            if 0 <= w_idx < n_wins:
                pt = float(arr[w_idx, bi]["pi_bp"])
                po = float(np.mean(np.delete(arr[w_idx]["pi_bp"], bi)))
                tt = float(arr[w_idx, bi]["tajima_d"])
                to = float(np.nanmean(np.delete(arr[w_idx]["tajima_d"], bi)))
                meta_pi_t[li, oi] = pt
                meta_pi_o[li, oi] = po
                meta_ln_ratio[li, oi] = np.log((po + eps) / (pt + eps))
                meta_td_t[li, oi] = tt
                meta_td_o[li, oi] = to
                meta_dtd[li, oi] = tt - to

        # Fill +-1000 kb ROH carrier trajectory
        for oi, off_kb in enumerate(roh_offsets_kb):
            p_query = lead_pos + int(off_kb) * 1000
            if p_query >= 1:
                th, tt_n, oh, oo_n = roh_carrier_counts(chrom, p_query, t_breed)
                meta_roh_t[li, oi] = th / tt_n
                meta_roh_o[li, oi] = oh / oo_n

    loc_df = pd.DataFrame(locus_rows)
    loc_df["roh_fisher_fdr_bh"] = multipletests(loc_df["roh_fisher_p_greater"], method="fdr_bh")[1]
    loc_df.to_csv(OUT / "Fig4D_locus_selection_and_ROH_summary.tsv", sep="\t", index=False)

    # Genome-wide Mann-Whitney U + 10,000-iteration breed-matched permutation test across the 16 loci
    obs_ln_arr = np.array(obs_ln_pi_list, dtype=float)
    obs_dtd_arr = np.array(obs_dtd_list, dtype=float)
    pooled_bg_ln = np.concatenate([bg_ln_pi[bi] for bi in set(obs_target_bis)])
    pooled_bg_dtd = np.concatenate([bg_dtd[bi][~np.isnan(bg_dtd[bi])] for bi in set(obs_target_bis)])

    mwu_pi_stat, mwu_pi_p = mannwhitneyu(obs_ln_arr, pooled_bg_ln, alternative="greater")
    mwu_td_stat, mwu_td_p = mannwhitneyu(obs_dtd_arr, pooled_bg_dtd, alternative="less")
    mwu_td_two_p = mannwhitneyu(obs_dtd_arr, pooled_bg_dtd, alternative="two-sided")[1]

    rng = np.random.default_rng(20261205)
    n_perm = 10000
    perm_ln_means = np.zeros(n_perm, dtype=float)
    perm_td_means = np.zeros(n_perm, dtype=float)
    for bi in obs_target_bis:
        arr_p = bg_ln_pi[bi]
        arr_d = bg_dtd[bi]
        arr_d = arr_d[~np.isnan(arr_d)]
        perm_ln_means += rng.choice(arr_p, size=n_perm, replace=True)
        perm_td_means += rng.choice(arr_d, size=n_perm, replace=True)
    perm_ln_means /= len(obs_target_bis)
    perm_td_means /= len(obs_target_bis)

    obs_ln_mean = float(obs_ln_arr.mean())
    obs_td_mean = float(obs_dtd_arr.mean())
    perm_pi_p = float((1 + np.sum(perm_ln_means >= obs_ln_mean)) / (1 + n_perm))
    perm_td_p_less = float((1 + np.sum(perm_td_means <= obs_td_mean)) / (1 + n_perm))

    # Build Fig4D_meta_profile_pi_ROH.tsv (tidy table with track='pi_tajimad_500kb' and track='roh_1000kb')
    meta_rows = []
    for oi, off_kb in enumerate(pi_offsets_kb):
        v_pi_t = meta_pi_t[:, oi]
        v_pi_o = meta_pi_o[:, oi]
        v_ln = meta_ln_ratio[:, oi]
        v_td_t = meta_td_t[:, oi]
        v_td_o = meta_td_o[:, oi]
        v_dtd = meta_dtd[:, oi]
        n_ok = int(np.sum(~np.isnan(v_ln)))
        meta_rows.append({
            "profile_track": "pi_tajimad_500kb",
            "offset_kb": int(off_kb),
            "n_loci": n_ok,
            "target_mean": float(np.nanmean(v_pi_t)),
            "target_se": float(np.nanstd(v_pi_t, ddof=1) / np.sqrt(n_ok)),
            "other43_mean": float(np.nanmean(v_pi_o)),
            "other43_se": float(np.nanstd(v_pi_o, ddof=1) / np.sqrt(n_ok)),
            "contrast_mean": float(np.nanmean(v_ln)),
            "contrast_se": float(np.nanstd(v_ln, ddof=1) / np.sqrt(n_ok)),
            "contrast_median": float(np.nanmedian(v_ln)),
            "tajimaD_target_mean": float(np.nanmean(v_td_t)),
            "tajimaD_other43_mean": float(np.nanmean(v_td_o)),
            "delta_tajimaD_mean": float(np.nanmean(v_dtd)),
            "delta_tajimaD_se": float(np.nanstd(v_dtd, ddof=1) / np.sqrt(max(1, int(np.sum(~np.isnan(v_dtd)))))),
        })
    for oi, off_kb in enumerate(roh_offsets_kb):
        rt = meta_roh_t[:, oi]
        ro = meta_roh_o[:, oi]
        rd = rt - ro
        n_ok = int(np.sum(~np.isnan(rd)))
        meta_rows.append({
            "profile_track": "roh_1000kb",
            "offset_kb": int(off_kb),
            "n_loci": n_ok,
            "target_mean": float(np.nanmean(rt)),
            "target_se": float(np.nanstd(rt, ddof=1) / np.sqrt(n_ok)),
            "other43_mean": float(np.nanmean(ro)),
            "other43_se": float(np.nanstd(ro, ddof=1) / np.sqrt(n_ok)),
            "contrast_mean": float(np.nanmean(rd)),
            "contrast_se": float(np.nanstd(rd, ddof=1) / np.sqrt(n_ok)),
            "contrast_median": float(np.nanmedian(rd)),
            "tajimaD_target_mean": np.nan,
            "tajimaD_other43_mean": np.nan,
            "delta_tajimaD_mean": np.nan,
            "delta_tajimaD_se": np.nan,
        })
    pd.DataFrame(meta_rows).to_csv(OUT / "Fig4D_meta_profile_pi_ROH.tsv", sep="\t", index=False)

    print("\n=== 16 Locked Loci Selection & ROH Summary ===")
    print(loc_df[["display_label", "target_breed", "ln_pi_other_over_target", "ln_pi_genome_percentile", "delta_tajimaD_target_minus_other", "roh_target_rate", "roh_other43_rate", "roh_fisher_p_greater", "roh_fisher_fdr_bh"]].to_string(index=False))

    summary_stats = {
        "n_locked_loci": len(loc_df),
        "n_valid_bg_windows": int(valid_w.sum()),
        "obs_16loci_mean_ln_pi_ratio": obs_ln_mean,
        "obs_16loci_median_ln_pi_ratio": float(np.median(obs_ln_arr)),
        "bg_mean_ln_pi_ratio": float(pooled_bg_ln.mean()),
        "mwu_ln_pi_p_greater": float(mwu_pi_p),
        "perm10k_ln_pi_p_greater": perm_pi_p,
        "obs_16loci_mean_delta_tajimaD": obs_td_mean,
        "obs_16loci_median_delta_tajimaD": float(np.median(obs_dtd_arr)),
        "bg_mean_delta_tajimaD": float(pooled_bg_dtd.mean()),
        "mwu_delta_tajimaD_p_less": float(mwu_td_p),
        "mwu_delta_tajimaD_p_two_sided": float(mwu_td_two_p),
        "perm10k_delta_tajimaD_p_less": perm_td_p_less,
        "n_loci_roh_fdr_lt_0.05": int((loc_df["roh_fisher_fdr_bh"] < 0.05).sum()),
        "mean_roh_rate_target_at_lead": float(loc_df["roh_target_rate"].mean()),
        "mean_roh_rate_other43_at_lead": float(loc_df["roh_other43_rate"].mean()),
    }
    print("\n=== Module 2 Global Permutation and Enrichment Tests ===")
    print(json.dumps(summary_stats, indent=2))
    return summary_stats


def main() -> None:
    lengths = load_autosome_lengths(REFS / "GCF_002742125.1_Oar_rambouillet_v1.0_assembly_report.txt")
    auto_len_bp = sum(lengths.values())
    print(f"Oar_rambouillet_v1.0 total autosomal length (chr1-26): {auto_len_bp:,} bp ({auto_len_bp/1e6:.2f} Mb)")

    breeds_df = pd.read_csv(PI_DIR / "breeds_order.tsv", sep="\t")
    breeds = breeds_df["Breed"].astype(str).tolist()
    meta_df = pd.read_csv(INP / "reference_sample_sheet_1289_44breed.csv")

    xval = cross_validate_cpp_on_chr26(breeds, meta_df)
    _, _, all_hom = run_roh_summary(meta_df, auto_len_bp)
    stats = run_16_loci_selection_and_roh(breeds, meta_df, all_hom)

    audit = {
        "autosomal_length_bp_v1": auto_len_bp,
        "roh_params": "plink1.9 --sheep --homozyg --homozyg-kb 500 --homozyg-snp 50 --homozyg-density 50 --homozyg-gap 1000 --homozyg-window-snp 50 --homozyg-window-het 1 --homozyg-window-missing 5 --homozyg-window-threshold 0.05",
        "cpp_python_cross_validation": xval,
        "selection_and_roh_stats": stats,
    }
    (OUT / "module2_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
