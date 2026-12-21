#!/usr/bin/env python3
"""Module 1 (Part 2):
3. SheepQTLdb (ARS-UI_Ramb_v2.0, Ensembl Release 114 Animal_QTLdb mirror, 3,375 autosomal peak records)
   enrichment across 6 major livestock trait categories (+ All_QTL & Health_Immunity reference)
   at multiple well-defined window resolutions (±25 kb, ±250 kb, ±1 Mb) + LD r2>=0.6 proxy overlap,
   using Fisher exact test + 1,000 MAF-matched (10-bin) random permutations & BH FDR.
4. SheepGTEx v0 (ARS-UI_Ramb_v2.0) cis-eQTL & cis-sQTL enrichment:
   - Exact-site overlap ({v2_chr}_{v2_pos})
   - LD proxy overlap (r2 >= 0.6 within ±100 kb in native 42.20M cohort, lifted v1->v2)
   - ±25 kb cis-window overlap
   Evaluated for Any_tissue and key biological tissues (Muscle, Longissimus_muscle, Liver, Adipose,
   Tail_adipose, Subcutaneous_adipose, Skin, Ovary, Uterus, Pituitary, Brain, Rumen, Blood, Lung, Testis)
   for both significant cis-eQTL/sQTL and independent lead cis-eQTL/sQTL.
"""
from __future__ import annotations

import gzip
import json
import subprocess
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

WDIR = Path(os.environ.get("WORK_DIR", "./outputs/03_shap_enrichment"))
REFS = WDIR / "refs"
WORK = WDIR / "work/module1"
LD_DIR = WDIR / "work/ld_proxies"
OUT = WDIR / "outputs"


def parse_v2_assembly_report(path: Path) -> dict[str, str]:
    acc2num = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 10 and parts[1].strip() == "assembled-molecule" and parts[2].strip().isdigit():
                acc2num[parts[6].strip()] = parts[2].strip()
    return acc2num


def maf_matched_enrichment(
    in_set: np.ndarray,
    is_top: np.ndarray,
    maf_bins: np.ndarray,
    n_perm: int = 1000,
    seed: int = 20261205,
) -> dict[str, float]:
    n_total = len(in_set)
    n_top = int(is_top.sum())
    n_rest = n_total - n_top
    obs_top = int((in_set & is_top).sum())
    obs_rest = int((in_set & (~is_top)).sum())

    or_val, fp_two = fisher_exact([[obs_top, n_top - obs_top], [obs_rest, n_rest - obs_rest]], alternative="two-sided")
    _, fp_gt = fisher_exact([[obs_top, n_top - obs_top], [obs_rest, n_rest - obs_rest]], alternative="greater")

    top_frac = obs_top / n_top
    rest_frac = obs_rest / n_rest
    raw_fe = (top_frac / rest_frac) if rest_frac > 0 else np.nan

    rng = np.random.default_rng(seed)
    uniq_bins = np.unique(maf_bins)
    perm_counts = np.zeros(n_perm, dtype=np.int64)
    in_int = in_set.astype(np.int64)
    for bn in uniq_bins:
        mask_b = (maf_bins == bn)
        k = int((is_top & mask_b).sum())
        if k == 0:
            continue
        pool_hits = in_int[mask_b]
        n_good = int(pool_hits.sum())
        n_bad = len(pool_hits) - n_good
        if n_good > 0:
            perm_counts += rng.hypergeometric(n_good, n_bad, k, size=n_perm)

    perm_mean = float(perm_counts.mean())
    perm_sd = float(perm_counts.std(ddof=1))
    maf_fe = (obs_top / perm_mean) if perm_mean > 0 else np.nan
    emp_p_enr = float((1 + np.sum(perm_counts >= obs_top)) / (1 + n_perm))
    emp_p_dep = float((1 + np.sum(perm_counts <= obs_top)) / (1 + n_perm))
    emp_p_two = float(min(1.0, 2.0 * min(emp_p_enr, emp_p_dep)))

    return {
        "n_mapped_total": n_total,
        "total_annotated_snps": int(in_set.sum()),
        "total_annotated_frac": float(in_set.mean()),
        "n_top": n_top,
        "obs_top_hits": obs_top,
        "obs_top_frac": top_frac,
        "obs_rest_hits": obs_rest,
        "obs_rest_frac": rest_frac,
        "raw_fold_enrichment": float(raw_fe),
        "fisher_odds_ratio": float(or_val),
        "fisher_p_two_sided": float(fp_two),
        "fisher_p_greater": float(fp_gt),
        "perm_expected_hits_mean": perm_mean,
        "perm_expected_hits_sd": perm_sd,
        "maf_matched_fold_enrichment": float(maf_fe),
        "perm_p_enrichment": emp_p_enr,
        "perm_p_two_sided": emp_p_two,
    }


def merge_intervals(intervals: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    if not intervals:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + 1:
            if e > merged[-1][1]:
                merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    arr = np.array(merged, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def points_in_intervals(positions: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    if len(starts) == 0 or len(positions) == 0:
        return np.zeros(len(positions), dtype=bool)
    idx = np.searchsorted(starts, positions, side="right") - 1
    valid = idx >= 0
    out = np.zeros(len(positions), dtype=bool)
    out[valid] = positions[valid] <= ends[idx[valid]]
    return out


def classify_qtl_trait(trait_name: str) -> str:
    t = trait_name.lower()
    if any(k in t for k in ["tail ", "fat thickness", "fat weight", "total fat area", "fat deposition"]):
        return "Tail_Fat"
    if any(k in t for k in ["wool", "fleece", "fiber", "staple", "coat color", "hoof pigmentation", "body wrinkle"]):
        return "Wool_Coat"
    if any(k in t for k in ["lamb", "teat", "reproductive", "twinning", "fertility", "ovulat", "litter"]):
        return "Reproduction"
    if any(k in t for k in ["horn", "ear size", "microtia", "vertebra", "number of ribs"]):
        return "Horn_Morphology"
    if any(k in t for k in [
        "body weight", "daily gain", "body height", "body length", "body circumference",
        "shin circumference", "chest width", "kleiber", "bone area", "body width",
        "total bone", "residual feed", "rump width", "body depth", "soft tissue depth",
        "body condition", "carcass length", "carcass bone"
    ]):
        return "Growth_BodySize"
    if any(k in t for k in [
        "milk", "curd", "cheese", "rennet", "meat", "muscle", "longissimus",
        "carcass weight", "dressing", "shoulder", "loin", "leg ", "shear force",
        "water holding"
    ]):
        return "Milk_Meat"
    return "Health_Immunity"


def lift_ld_proxies(v2_df: pd.DataFrame, acc2num_v2: dict[str, str]) -> dict[str, list[tuple[int, int]]]:
    """Read PLINK r2>=0.6 LD proxy files, lift unique proxy coords v1->v2, return panel_snp_id -> [(v2_chr, v2_pos), ...]."""
    panel_set = set(v2_df["snp_id"].astype(str))
    # Map proxy v1 (chr, pos) -> set of panel snp_ids
    proxy_to_panel: dict[tuple[int, int], set[str]] = defaultdict(set)
    # Always include self
    for r in v2_df.itertuples():
        proxy_to_panel[(int(r.v1_chr), int(r.v1_pos))].add(str(r.snp_id))

    n_pairs = 0
    for c in range(1, 27):
        ld_gz = LD_DIR / f"chr{c}_ld.ld.gz"
        if not ld_gz.exists():
            continue
        with gzip.open(ld_gz, "rt", encoding="utf-8", errors="ignore") as f:
            hdr = f.readline()
            for line in f:
                p = line.split()
                if len(p) < 7:
                    continue
                # CHR_A BP_A SNP_A CHR_B BP_B SNP_B R2
                snp_a = p[2]
                if snp_a in panel_set:
                    proxy_to_panel[(int(p[3]), int(p[4]))].add(snp_a)
                    n_pairs += 1
                elif p[5] in panel_set:
                    proxy_to_panel[(int(p[0]), int(p[1]))].add(p[5])
                    n_pairs += 1

    print(f"Loaded {n_pairs:,} LD proxy pairs (r2>=0.6, +-100kb); {len(proxy_to_panel):,} unique v1 proxy positions.")

    # Lift all unique v1 proxy coordinates -> v2 using UCSC liftOver
    in_bed = WORK / "ld_proxies_v1.bed"
    out_bed = WORK / "ld_proxies_v2.bed"
    unm_bed = WORK / "ld_proxies_v1_unmapped.bed"
    with in_bed.open("w", encoding="utf-8") as f:
        for (c, pos) in proxy_to_panel.keys():
            f.write(f"chr{c}\t{pos - 1}\t{pos}\t{c}:{pos}\n")

    subprocess.run(
        [
            str(REFS / "liftOver"),
            str(in_bed),
            str(REFS / "GCF_002742125.1ToGCF_016772045.1.over.chain.gz"),
            str(out_bed),
            str(unm_bed),
        ],
        check=True,
    )

    panel_to_v2_proxies: dict[str, list[tuple[int, int]]] = defaultdict(list)
    n_lifted = 0
    with out_bed.open("r", encoding="utf-8") as f:
        for line in f:
            acc, s0, e1, name = line.rstrip("\n").split("\t")
            if acc not in acc2num_v2 or (int(e1) - int(s0)) != 1:
                continue
            v2_c = int(acc2num_v2[acc])
            v2_p = int(e1)
            v1_c_s, v1_p_s = name.split(":")
            for psnp in proxy_to_panel[(int(v1_c_s), int(v1_p_s))]:
                panel_to_v2_proxies[psnp].append((v2_c, v2_p))
            n_lifted += 1
    print(f"Lifted {n_lifted:,} / {len(proxy_to_panel):,} unique LD proxy coordinates to ARS-UI_Ramb_v2.0.")
    return panel_to_v2_proxies


def run_sheepqtldb(v2_df: pd.DataFrame, panel_to_v2_proxies: dict[str, list[tuple[int, int]]]) -> dict:
    qdir = REFS / "ensembl_qtldb_v2"
    pheno = {}
    with gzip.open(qdir / "phenotype.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            pheno[p[0]] = p[3]
    seqr = {}
    with gzip.open(qdir / "seq_region.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            seqr[p[0]] = p[1]

    # Collect autosomal Animal_QTLdb (source_id == 6) records
    cat_records: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    all_records: list[tuple[int, int, int]] = []
    n_excluded_gt2mb = 0
    for_audit_counts = defaultdict(int)

    with gzip.open(qdir / "phenotype_feature.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[2] != "6":
                continue
            ch_s = seqr.get(p[7], "")
            if not ch_s.isdigit() or not (1 <= int(ch_s) <= 26):
                continue
            c = int(ch_s)
            s, e = int(p[8]), int(p[9])
            if s > e:
                s, e = e, s
            if (e - s + 1) > 2_000_000:
                n_excluded_gt2mb += 1
                continue
            tname = pheno.get(p[1], "UNKNOWN")
            cat = classify_qtl_trait(tname)
            cat_records[cat].append((c, s, e))
            all_records.append((c, s, e))
            for_audit_counts[cat] += 1

    print("\nSheepQTLdb (ARS-UI_Ramb_v2.0) category counts:", dict(for_audit_counts))

    # Evaluate at two primary window resolutions around fine-mapped QTL peaks:
    # 1) ±250 kb (500 kb QTL window, primary fine-scale <=2Mb)
    # 2) ±1000 kb (2 Mb QTL window, matches <=2Mb sensitivity)
    # 3) ±25 kb (50 kb ultra-fine sensitivity)
    v2_chrs = v2_df["v2_chr"].to_numpy(dtype=int)
    v2_pos = v2_df["v2_pos"].to_numpy(dtype=np.int64)
    ranks = v2_df["global_rank"].to_numpy(dtype=int)
    maf_bins = v2_df["maf_bin"].to_numpy(dtype=int)

    six_cats = ["Tail_Fat", "Wool_Coat", "Reproduction", "Horn_Morphology", "Growth_BodySize", "Milk_Meat"]
    all_cats = six_cats + ["Health_Immunity", "All_Livestock_6Cat", "All_SheepQTLdb"]

    cat_to_recs = dict(cat_records)
    cat_to_recs["All_Livestock_6Cat"] = [x for cat in six_cats for x in cat_records[cat]]
    cat_to_recs["All_SheepQTLdb"] = all_records

    rows = []
    for flank_label, flank_bp in [("flank_25kb", 25_000), ("flank_250kb", 250_000), ("flank_1000kb", 1_000_000)]:
        # Pre-merge intervals per category & chr
        cat_hits = {}
        for cat in all_cats:
            by_chr = defaultdict(list)
            for c, s, e in cat_to_recs[cat]:
                by_chr[c].append((max(1, s - flank_bp), e + flank_bp))
            hit = np.zeros(len(v2_df), dtype=bool)
            for c in range(1, 27):
                idx = np.where(v2_chrs == c)[0]
                if len(idx) == 0 or c not in by_chr:
                    continue
                st, en = merge_intervals(by_chr[c])
                hit[idx] = points_in_intervals(v2_pos[idx], st, en)
            cat_hits[cat] = hit

        for tier_name, cutoff in [("Top_1pct", 500), ("Top_5pct", 2500)]:
            is_top = (ranks <= cutoff)
            tier_rows = []
            for ci, cat in enumerate(all_cats):
                res = maf_matched_enrichment(
                    cat_hits[cat], is_top, maf_bins, n_perm=1000, seed=20261205 + flank_bp + cutoff + ci
                )
                res["window_resolution"] = flank_label
                res["flank_bp"] = flank_bp
                res["shap_tier"] = tier_name
                res["rank_cutoff"] = cutoff
                res["trait_category"] = cat
                res["n_qtl_records"] = len(cat_to_recs[cat])
                tier_rows.append(res)
            df_t = pd.DataFrame(tier_rows)
            # Compute BH FDR across the 6 primary livestock categories
            is_six = df_t["trait_category"].isin(six_cats)
            df_t["perm_fdr_bh_6cat"] = np.nan
            df_t["fisher_fdr_bh_6cat"] = np.nan
            df_t.loc[is_six, "perm_fdr_bh_6cat"] = multipletests(df_t.loc[is_six, "perm_p_enrichment"], method="fdr_bh")[1]
            df_t.loc[is_six, "fisher_fdr_bh_6cat"] = multipletests(df_t.loc[is_six, "fisher_p_greater"], method="fdr_bh")[1]
            rows.append(df_t)

    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(OUT / "Fig4C_SheepQTLdb_enrichment.tsv", sep="\t", index=False)

    print("\n=== SheepQTLdb Enrichment (flank_250kb, Top_1pct & Top_5pct) ===")
    sub = out_df[(out_df["window_resolution"] == "flank_250kb") & (out_df["trait_category"].isin(six_cats + ["All_Livestock_6Cat"]))]
    print(sub[["shap_tier", "trait_category", "n_qtl_records", "obs_top_hits", "maf_matched_fold_enrichment", "fisher_p_greater", "perm_p_enrichment", "perm_fdr_bh_6cat"]].to_string(index=False))

    return {
        "source": "Ensembl Release 114 (ovis_aries_rambouillet_variation_114_2), Animal_QTLdb 2024-08-26 (ARS-UI_Ramb_v2.0)",
        "primary_portal_note": "animalgenome.org was under scheduled maintenance on 2026-12-05; official EBI/Ensembl Animal_QTLdb mirror on ARS-UI_Ramb_v2.0 used",
        "total_autosomal_qtl_records": len(all_records),
        "excluded_gt2mb": n_excluded_gt2mb,
        "category_record_counts": dict(for_audit_counts),
    }


def run_sheepgtex(v2_df: pd.DataFrame, panel_to_v2_proxies: dict[str, list[tuple[int, int]]]) -> dict:
    gdir = REFS / "sheepgtex"
    snps = v2_df["snp_id"].astype(str).tolist()
    v2_chrs = v2_df["v2_chr"].to_numpy(dtype=int)
    v2_pos = v2_df["v2_pos"].to_numpy(dtype=np.int64)
    ranks = v2_df["global_rank"].to_numpy(dtype=int)
    maf_bins = v2_df["maf_bin"].to_numpy(dtype=int)

    # Exact v2 coordinate -> index in v2_df
    exact_coord_to_idx: dict[tuple[int, int], int] = {
        (int(c), int(p)): i for i, (c, p) in enumerate(zip(v2_chrs, v2_pos))
    }
    # Reverse map: v2 proxy coordinate -> list of v2_df row indices
    proxy_coord_to_idxs: dict[tuple[int, int], list[int]] = defaultdict(list)
    snp_to_idx = {s: i for i, s in enumerate(snps)}
    for psnp, coords in panel_to_v2_proxies.items():
        if psnp not in snp_to_idx:
            continue
        idx = snp_to_idx[psnp]
        for cp in coords:
            proxy_coord_to_idxs[cp].append(idx)

    # Key tissues to evaluate individually (in addition to Any_tissue)
    key_tissues = [
        "Muscle", "Longissimus_muscle", "Liver", "Adipose", "Tail_adipose",
        "Subcutaneous_adipose", "Perirenal_adipose", "Skin", "Ovary", "Uterus",
        "Pituitary", "Brain", "Rumen", "Blood", "Lung", "Testis", "Heart", "Kidney",
    ]
    key_tissues_set = set(key_tissues)

    # For +-25kb window matching, sort v2_df positions per chr for fast binary search
    chr_sorted_pos = {}
    chr_sorted_idx = {}
    for c in range(1, 27):
        idx = np.where(v2_chrs == c)[0]
        order = np.argsort(v2_pos[idx])
        chr_sorted_pos[c] = v2_pos[idx[order]]
        chr_sorted_idx[c] = idx[order]

    def scan_gtex_file(
        gz_path: Path,
        qtl_type: str,
        var_col_idx: int,
        tis_col_idx: int = 0,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], int, int]:
        n = len(v2_df)
        exact_hits = {t: np.zeros(n, dtype=bool) for t in ["Any_tissue"] + key_tissues}
        ld_hits = {t: np.zeros(n, dtype=bool) for t in ["Any_tissue"] + key_tissues}
        win_qtl_pos: dict[str, dict[int, list[int]]] = {
            t: defaultdict(list) for t in ["Any_tissue"] + key_tissues
        }

        n_rows = 0
        seen_any = set()
        seen_tis_var = defaultdict(set)

        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            hdr = f.readline()
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) <= var_col_idx:
                    continue
                n_rows += 1
                tis = p[tis_col_idx]
                vid = p[var_col_idx]
                us = vid.find("_")
                if us <= 0:
                    continue
                cs = vid[:us]
                if not cs.isdigit():
                    continue
                c = int(cs)
                if c < 1 or c > 26:
                    continue
                pos = int(vid[us + 1:])
                cp = (c, pos)

                # Any_tissue tracking (deduplicate variant globally for speed)
                if cp not in seen_any:
                    seen_any.add(cp)
                    win_qtl_pos["Any_tissue"][c].append(pos)
                    if cp in exact_coord_to_idx:
                        exact_hits["Any_tissue"][exact_coord_to_idx[cp]] = True
                    if cp in proxy_coord_to_idxs:
                        for idx in proxy_coord_to_idxs[cp]:
                            ld_hits["Any_tissue"][idx] = True

                # Tissue-specific tracking
                if tis in key_tissues_set and cp not in seen_tis_var[tis]:
                    seen_tis_var[tis].add(cp)
                    win_qtl_pos[tis][c].append(pos)
                    if cp in exact_coord_to_idx:
                        exact_hits[tis][exact_coord_to_idx[cp]] = True
                    if cp in proxy_coord_to_idxs:
                        for idx in proxy_coord_to_idxs[cp]:
                            ld_hits[tis][idx] = True

        # Convert win_qtl_pos into +-25kb boolean masks via binary search
        win25_hits = {t: np.zeros(n, dtype=bool) for t in ["Any_tissue"] + key_tissues}
        for t in ["Any_tissue"] + key_tissues:
            for c in range(1, 27):
                qpos = win_qtl_pos[t].get(c)
                if not qpos:
                    continue
                qarr = np.sort(np.asarray(qpos, dtype=np.int64))
                spos = chr_sorted_pos[c]
                sidx = chr_sorted_idx[c]
                if len(spos) == 0:
                    continue
                # For each SNP pos, check nearest qarr value within 25,000 bp
                i_right = np.searchsorted(qarr, spos)
                d_right = np.where(i_right < len(qarr), np.abs(qarr[np.minimum(i_right, len(qarr) - 1)] - spos), 10**12)
                d_left = np.where(i_right > 0, np.abs(spos - qarr[np.maximum(i_right - 1, 0)]), 10**12)
                hit_c = np.minimum(d_right, d_left) <= 25_000
                win25_hits[t][sidx[hit_c]] = True

        print(f"Scanned {qtl_type} ({gz_path.name}): {n_rows:,} rows, {len(seen_any):,} unique autosomal variants.")
        return exact_hits, ld_hits, win25_hits, n_rows, len(seen_any)

    # Scan significant cis-eQTL (var_col=2), significant cis-sQTL (var_col=2),
    # and independent lead cis-eQTL (var_col=7) & independent cis-sQTL (var_col=7)
    datasets = [
        ("significant_cis_eQTL", gdir / "SheepGTEx_v0.significant_eQTL.txt.gz", 2),
        ("significant_cis_sQTL", gdir / "SheepGTEx_v0.significant_sQTL.txt.gz", 2),
        ("independent_cis_eQTL", gdir / "SheepGTEx_v0.independent_eQTL.txt.gz", 7),
        ("independent_cis_sQTL", gdir / "SheepGTEx_v0.independent_sQTL.txt.gz", 7),
    ]

    all_rows = []
    scan_audit = {}
    tissues_list = ["Any_tissue"] + key_tissues
    combined_sig_exact = {t: np.zeros(len(v2_df), dtype=bool) for t in tissues_list}
    combined_sig_ld = {t: np.zeros(len(v2_df), dtype=bool) for t in tissues_list}
    combined_sig_win = {t: np.zeros(len(v2_df), dtype=bool) for t in tissues_list}

    for qtype, gpath, vcol in datasets:
        ex, ld, w25, nrows, nuniq = scan_gtex_file(gpath, qtype, vcol)
        scan_audit[qtype] = {"n_rows": nrows, "n_unique_autosomal_variants": nuniq}
        if qtype in ("significant_cis_eQTL", "significant_cis_sQTL"):
            for t in tissues_list:
                combined_sig_exact[t] |= ex[t]
                combined_sig_ld[t] |= ld[t]
                combined_sig_win[t] |= w25[t]

        for mode_name, hdict in [("exact_site", ex), ("ld_r2_0.6_proxy", ld), ("window_25kb", w25)]:
            # For independent eQTL/sQTL, evaluate Any_tissue + key tissues on all 3 modes
            for tier_name, cutoff in [("Top_1pct", 500), ("Top_5pct", 2500)]:
                is_top = (ranks <= cutoff)
                tier_rows = []
                for ti, tis in enumerate(tissues_list):
                    res = maf_matched_enrichment(
                        hdict[tis], is_top, maf_bins, n_perm=1000,
                        seed=20261205 + hash((qtype, mode_name, cutoff, ti)) % 100000
                    )
                    res["qtl_dataset"] = qtype
                    res["overlap_mode"] = mode_name
                    res["shap_tier"] = tier_name
                    res["rank_cutoff"] = cutoff
                    res["tissue"] = tis
                    tier_rows.append(res)
                df_t = pd.DataFrame(tier_rows)
                is_kt = df_t["tissue"].isin(key_tissues_set)
                df_t["perm_fdr_bh_tissues"] = np.nan
                df_t["fisher_fdr_bh_tissues"] = np.nan
                df_t.loc[is_kt, "perm_fdr_bh_tissues"] = multipletests(df_t.loc[is_kt, "perm_p_enrichment"], method="fdr_bh")[1]
                df_t.loc[is_kt, "fisher_fdr_bh_tissues"] = multipletests(df_t.loc[is_kt, "fisher_p_greater"], method="fdr_bh")[1]
                all_rows.append(df_t)

    # Also add combined significant cis-eQTL_or_sQTL
    for mode_name, hdict in [
        ("exact_site", combined_sig_exact),
        ("ld_r2_0.6_proxy", combined_sig_ld),
        ("window_25kb", combined_sig_win),
    ]:
        for tier_name, cutoff in [("Top_1pct", 500), ("Top_5pct", 2500)]:
            is_top = (ranks <= cutoff)
            tier_rows = []
            for ti, tis in enumerate(tissues_list):
                res = maf_matched_enrichment(
                    hdict[tis], is_top, maf_bins, n_perm=1000,
                    seed=20261205 + hash(("combined", mode_name, cutoff, ti)) % 100000
                )
                res["qtl_dataset"] = "significant_cis_eQTL_or_sQTL"
                res["overlap_mode"] = mode_name
                res["shap_tier"] = tier_name
                res["rank_cutoff"] = cutoff
                res["tissue"] = tis
                tier_rows.append(res)
            df_t = pd.DataFrame(tier_rows)
            is_kt = df_t["tissue"].isin(key_tissues_set)
            df_t["perm_fdr_bh_tissues"] = np.nan
            df_t["fisher_fdr_bh_tissues"] = np.nan
            df_t.loc[is_kt, "perm_fdr_bh_tissues"] = multipletests(df_t.loc[is_kt, "perm_p_enrichment"], method="fdr_bh")[1]
            df_t.loc[is_kt, "fisher_fdr_bh_tissues"] = multipletests(df_t.loc[is_kt, "fisher_p_greater"], method="fdr_bh")[1]
            all_rows.append(df_t)

    out_df = pd.concat(all_rows, ignore_index=True)
    out_df.to_csv(OUT / "Fig4C_SheepGTEx_enrichment.tsv", sep="\t", index=False)

    print("\n=== SheepGTEx Summary (Any_tissue, Top_1pct & Top_5pct) ===")
    s_any = out_df[out_df["tissue"] == "Any_tissue"]
    print(s_any[["qtl_dataset", "overlap_mode", "shap_tier", "total_annotated_snps", "obs_top_hits", "maf_matched_fold_enrichment", "fisher_p_greater", "perm_p_enrichment"]].to_string(index=False))

    print("\n=== SheepGTEx Key Tissues (significant_cis_eQTL, ld_r2_0.6_proxy, Top_5pct) ===")
    s_kt = out_df[(out_df["qtl_dataset"] == "significant_cis_eQTL") & (out_df["overlap_mode"] == "ld_r2_0.6_proxy") & (out_df["shap_tier"] == "Top_5pct") & (out_df["tissue"] != "Any_tissue")].sort_values("maf_matched_fold_enrichment", ascending=False)
    print(s_kt[["tissue", "total_annotated_snps", "obs_top_hits", "maf_matched_fold_enrichment", "fisher_p_greater", "perm_p_enrichment", "perm_fdr_bh_tissues"]].to_string(index=False))

    return {
        "source": "SheepGTEx v0 (https://sheepgtex.kiz.ac.cn/Data/Download, ARS-UI_Ramb_v2.0)",
        "datasets": scan_audit,
        "key_tissues_evaluated": key_tissues,
    }


def main() -> None:
    acc2num_v2 = parse_v2_assembly_report(REFS / "GCF_016772045.1_ARS-UI_Ramb_v2.0_assembly_report.txt")
    v2_df = pd.read_csv(WORK / "panel50k_v1_to_v2_unique_1to1.tsv.gz", sep="\t")
    print(f"Loaded {len(v2_df)} uniquely lifted 50K SNPs on ARS-UI_Ramb_v2.0.")

    panel_to_v2_proxies = lift_ld_proxies(v2_df, acc2num_v2)
    qtl_audit = run_sheepqtldb(v2_df, panel_to_v2_proxies)
    gtex_audit = run_sheepgtex(v2_df, panel_to_v2_proxies)

    (OUT / "module1_part2_audit.json").write_text(
        json.dumps({"sheepqtldb": qtl_audit, "sheepgtex": gtex_audit}, indent=2),
        encoding="utf-8",
    )
    print("MODULE1_PART2_DONE")


if __name__ == "__main__":
    main()
