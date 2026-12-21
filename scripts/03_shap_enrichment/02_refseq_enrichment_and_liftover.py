#!/usr/bin/env python3
"""Module 1 (Part 1):
1. Native Oar_rambouillet_v1.0 (GCF_002742125.1) GFF functional element annotation
   of all 50,000 input SNPs (CDS, UTR, Promoter_5kb, Intron, Downstream_5kb, Intergenic)
   + Fisher exact test & 1,000 MAF-matched (10-bin) permutation enrichment for Top 1% & Top 5%.
2. Official UCSC liftOver of the 50,000 SNPs from Oar_rambouillet_v1.0 -> ARS-UI_Ramb_v2.0
   keeping strictly unique 1-to-1 mapped autosomal SNPs + liftover_v1_to_v2_audit.json.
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
INP = WDIR / "inputs"
REFS = WDIR / "refs"
WORK = WDIR / "work" / "module1"
OUT = WDIR / "outputs"
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

MDIR = Path(os.environ.get("MODEL_DIR", "./outputs/02_classification_benchmark/final_50k_logistic"))
PLINK2 = os.environ.get("PLINK2", "plink2")


def parse_assembly_report(path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Return chr_num->refseq_acc, refseq_acc->chr_num, refseq_acc->ucsc_name."""
    num2acc, acc2num, acc2ucsc = {}, {}, {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            seq_role = parts[1].strip()
            assigned_mol = parts[2].strip()
            refseq_acc = parts[6].strip()
            ucsc_name = parts[9].strip()
            if seq_role == "assembled-molecule" and assigned_mol.isdigit():
                num2acc[assigned_mol] = refseq_acc
                acc2num[refseq_acc] = assigned_mol
                acc2ucsc[refseq_acc] = ucsc_name if ucsc_name != "na" else refseq_acc
    return num2acc, acc2num, acc2ucsc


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


def compute_50k_maf(f4a: pd.DataFrame) -> np.ndarray:
    """Compute exact global MAF for all 50,000 SNPs from final_panel.bed via plink2 --freq."""
    freq_prefix = WORK / "panel50k_freq"
    subprocess.run(
        [
            PLINK2, "--chr-set", "26", "--bfile", str(MDIR / "final_panel"),
            "--freq", "--threads", "8", "--out", str(freq_prefix),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    af = pd.read_csv(f"{freq_prefix}.afreq", sep=r"\s+")
    af["MAF"] = np.minimum(af["ALT_FREQS"].to_numpy(dtype=float), 1.0 - af["ALT_FREQS"].to_numpy(dtype=float))
    maf_map = dict(zip(af["ID"].astype(str), af["MAF"]))
    return np.array([maf_map[s] for s in f4a["snp_id"].astype(str)], dtype=float)


def maf_matched_permutation(
    in_set: np.ndarray,
    is_top: np.ndarray,
    maf_bins: np.ndarray,
    n_perm: int = 1000,
    seed: int = 20261205,
) -> dict[str, float]:
    """Fisher exact test (top vs rest) + 1,000 MAF-matched (10-bin) random permutations."""
    n_total = len(in_set)
    n_top = int(is_top.sum())
    n_rest = n_total - n_top

    obs_top = int((in_set & is_top).sum())
    obs_rest = int((in_set & (~is_top)).sum())
    a = obs_top
    b = n_top - obs_top
    c = obs_rest
    d = n_rest - obs_rest
    odds_ratio, fisher_p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    _, fisher_p_greater = fisher_exact([[a, b], [c, d]], alternative="greater")

    top_rate = obs_top / n_top
    bg_rate = obs_rest / n_rest
    raw_fe = (top_rate / bg_rate) if bg_rate > 0 else np.nan

    # MAF-matched sampling across 10 bins
    rng = np.random.default_rng(seed)
    uniq_bins = np.unique(maf_bins)
    bin_indices = {bn: np.where(maf_bins == bn)[0] for bn in uniq_bins}
    bin_k = {bn: int((is_top & (maf_bins == bn)).sum()) for bn in uniq_bins}

    perm_counts = np.zeros(n_perm, dtype=np.int64)
    in_set_int = in_set.astype(np.int64)
    for bn in uniq_bins:
        k = bin_k[bn]
        if k == 0:
            continue
        pool = bin_indices[bn]
        pool_hits = in_set_int[pool]
        m = len(pool)
        # Exact hypergeometric sampling per bin (identical to drawing k SNPs without replacement from bin)
        n_good = int(pool_hits.sum())
        n_bad = m - n_good
        if n_good > 0:
            perm_counts += rng.hypergeometric(n_good, n_bad, k, size=n_perm)

    perm_mean = float(perm_counts.mean())
    perm_sd = float(perm_counts.std(ddof=1))
    maf_fe = (obs_top / perm_mean) if perm_mean > 0 else np.nan
    emp_p_enrich = float((1 + np.sum(perm_counts >= obs_top)) / (1 + n_perm))
    emp_p_deplete = float((1 + np.sum(perm_counts <= obs_top)) / (1 + n_perm))
    emp_p_two = float(min(1.0, 2.0 * min(emp_p_enrich, emp_p_deplete)))

    return {
        "n_top": n_top,
        "obs_top_hits": obs_top,
        "obs_top_frac": top_rate,
        "obs_rest_hits": obs_rest,
        "obs_rest_frac": bg_rate,
        "raw_fold_enrichment": float(raw_fe),
        "fisher_odds_ratio": float(odds_ratio),
        "fisher_p_two_sided": float(fisher_p),
        "fisher_p_greater": float(fisher_p_greater),
        "perm_expected_hits_mean": perm_mean,
        "perm_expected_hits_sd": perm_sd,
        "maf_matched_fold_enrichment": float(maf_fe),
        "perm_p_enrichment": emp_p_enrich,
        "perm_p_two_sided": emp_p_two,
    }


def run_part1_functional_annotation(f4a: pd.DataFrame, acc2num_v1: dict[str, str]) -> None:
    gff_path = REFS / "GCF_002742125.1_Oar_rambouillet_v1.0_genomic.gff.gz"
    cds_iv = defaultdict(list)
    exon_iv = defaultdict(list)
    gene_iv = defaultdict(list)
    prom_iv = defaultdict(list)
    down_iv = defaultdict(list)

    n_genes = 0
    with gzip.open(gff_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            seqid = parts[0]
            if seqid not in acc2num_v1:
                continue
            chrom = int(acc2num_v1[seqid])
            ftype = parts[2]
            start = int(parts[3])
            end = int(parts[4])
            strand = parts[6]
            if ftype == "CDS":
                cds_iv[chrom].append((start, end))
            elif ftype == "exon":
                exon_iv[chrom].append((start, end))
            elif ftype in ("gene", "pseudogene"):
                n_genes += 1
                gene_iv[chrom].append((start, end))
                if strand == "+":
                    prom_iv[chrom].append((max(1, start - 5000), max(1, start - 1)))
                    down_iv[chrom].append((end + 1, end + 5000))
                else:
                    prom_iv[chrom].append((end + 1, end + 5000))
                    down_iv[chrom].append((max(1, start - 5000), max(1, start - 1)))

    print(f"Parsed v1.0 GFF: {n_genes} autosomal genes/pseudogenes.")

    # Priority classification: CDS > UTR (exon & not CDS) > Promoter_5kb > Intron (gene & not exon) > Downstream_5kb > Intergenic
    cats = np.full(len(f4a), "Intergenic", dtype=object)
    chroms = f4a["chromosome"].to_numpy(dtype=int)
    pos = f4a["position"].to_numpy(dtype=np.int64)

    for c in range(1, 27):
        idx = np.where(chroms == c)[0]
        if len(idx) == 0:
            continue
        p = pos[idx]
        is_cds = points_in_intervals(p, *merge_intervals(cds_iv[c]))
        is_exon = points_in_intervals(p, *merge_intervals(exon_iv[c]))
        is_gene = points_in_intervals(p, *merge_intervals(gene_iv[c]))
        is_prom = points_in_intervals(p, *merge_intervals(prom_iv[c]))
        is_down = points_in_intervals(p, *merge_intervals(down_iv[c]))

        is_utr = is_exon & (~is_cds)
        is_intron = is_gene & (~is_exon)

        # Assign from lowest to highest priority so highest wins
        c_lbl = np.full(len(idx), "Intergenic", dtype=object)
        c_lbl[is_down] = "Downstream_5kb"
        c_lbl[is_intron] = "Intron"
        c_lbl[is_prom] = "Promoter_5kb"
        c_lbl[is_utr] = "UTR"
        c_lbl[is_cds] = "CDS"
        cats[idx] = c_lbl

    f4a["functional_element"] = cats
    f4a["MAF"] = compute_50k_maf(f4a)
    f4a["maf_bin"] = pd.qcut(f4a["MAF"], q=10, labels=False, duplicates="drop").astype(int)
    f4a.to_csv(WORK / "panel50k_v1_annotated_with_maf.tsv.gz", sep="\t", index=False)

    print("Functional element counts across 50,000 SNPs:")
    print(f4a["functional_element"].value_counts().to_string())

    order_cats = ["CDS", "UTR", "Promoter_5kb", "Intron", "Downstream_5kb", "Intergenic"]
    rows = []
    for tier_name, cutoff in [("Top_1pct", 500), ("Top_5pct", 2500)]:
        is_top = (f4a["global_rank"].to_numpy(dtype=int) <= cutoff)
        tier_rows = []
        for i, cat in enumerate(order_cats):
            in_set = (cats == cat)
            res = maf_matched_permutation(in_set, is_top, f4a["maf_bin"].to_numpy(dtype=int), n_perm=1000, seed=20261205 + cutoff + i)
            res["shap_tier"] = tier_name
            res["rank_cutoff"] = cutoff
            res["functional_element"] = cat
            res["total_50k_count"] = int(in_set.sum())
            res["total_50k_frac"] = float(in_set.mean())
            tier_rows.append(res)
        # BH FDR within tier across 6 functional categories
        df_t = pd.DataFrame(tier_rows)
        df_t["fisher_fdr_bh"] = multipletests(df_t["fisher_p_two_sided"], method="fdr_bh")[1]
        df_t["perm_fdr_bh"] = multipletests(df_t["perm_p_two_sided"], method="fdr_bh")[1]
        rows.append(df_t)

    out_df = pd.concat(rows, ignore_index=True)
    cols = [
        "shap_tier", "rank_cutoff", "functional_element", "total_50k_count", "total_50k_frac",
        "n_top", "obs_top_hits", "obs_top_frac", "obs_rest_hits", "obs_rest_frac",
        "raw_fold_enrichment", "fisher_odds_ratio", "fisher_p_two_sided", "fisher_p_greater", "fisher_fdr_bh",
        "perm_expected_hits_mean", "perm_expected_hits_sd", "maf_matched_fold_enrichment",
        "perm_p_enrichment", "perm_p_two_sided", "perm_fdr_bh",
    ]
    out_df = out_df[cols]
    out_df.to_csv(OUT / "Fig4C_functional_element_enrichment.tsv", sep="\t", index=False)
    print("\n=== Fig4C_functional_element_enrichment.tsv ===")
    print(out_df[["shap_tier", "functional_element", "total_50k_count", "obs_top_hits", "maf_matched_fold_enrichment", "fisher_p_two_sided", "perm_p_enrichment", "perm_fdr_bh"]].to_string(index=False))


def run_part2_liftover(
    f4a: pd.DataFrame,
    num2acc_v1: dict[str, str],
    acc2num_v2: dict[str, str],
) -> None:
    chain_gz = REFS / "GCF_002742125.1ToGCF_016772045.1.over.chain.gz"
    liftover_bin = REFS / "liftOver"

    # Inspect chain seqid naming convention
    first_chain = ""
    with gzip.open(chain_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("chain "):
                first_chain = line.strip()
                break
    toks = first_chain.split()
    t_sample, q_sample = toks[2], toks[7]
    print(f"\nChain header sample: target={t_sample}, query={q_sample}")

    # Write 0-based 1-bp BED in v1.0 using RefSeq accessions (matches GCF chain tName)
    in_bed = WORK / "panel50k_v1.bed"
    out_bed = WORK / "panel50k_v2.bed"
    unmapped = WORK / "panel50k_v1_unmapped.bed"

    with in_bed.open("w", encoding="utf-8") as f:
        for r in f4a.itertuples():
            acc = f"chr{int(r.chromosome)}"
            p0 = int(r.position) - 1
            f.write(f"{acc}\t{p0}\t{p0 + 1}\t{r.snp_id}\n")

    subprocess.run(
        [str(liftover_bin), str(in_bed), str(chain_gz), str(out_bed), str(unmapped)],
        check=True,
    )

    # Parse mapped BED and enforce strictly unique 1-to-1 autosomal mapping
    mapped = pd.read_csv(out_bed, sep="\t", header=None, names=["v2_acc", "v2_start0", "v2_end", "snp_id"])
    mapped["v2_len"] = mapped["v2_end"] - mapped["v2_start0"]
    n_raw_mapped = len(mapped)

    # Filter to exact 1-bp mappings on assembled autosomes 1..26
    mapped["v2_chr"] = mapped["v2_acc"].map(acc2num_v2)
    on_auto = mapped["v2_chr"].notna() & (mapped["v2_len"] == 1)
    n_non_auto_or_len = int((~on_auto).sum())
    mapped = mapped[on_auto].copy()
    mapped["v2_chr"] = mapped["v2_chr"].astype(int)
    mapped["v2_pos"] = mapped["v2_end"].astype(int)  # 1-based position

    # Deduplicate: drop any v1 snp_id mapped >1 time OR any v2 (chr, pos) hit by >1 v1 snp_id
    dup_v1 = mapped.duplicated(subset=["snp_id"], keep=False)
    dup_v2 = mapped.duplicated(subset=["v2_chr", "v2_pos"], keep=False)
    n_dup_v1 = int(dup_v1.sum())
    n_dup_v2 = int(dup_v2.sum())
    unique_map = mapped[~(dup_v1 | dup_v2)].copy()

    # Check chromosome conservation (same autosome number v1 == v2)
    f4a_lookup = f4a.set_index("snp_id")
    unique_map["v1_chr"] = unique_map["snp_id"].map(f4a_lookup["chromosome"]).astype(int)
    unique_map["v1_pos"] = unique_map["snp_id"].map(f4a_lookup["position"]).astype(int)
    unique_map["global_rank"] = unique_map["snp_id"].map(f4a_lookup["global_rank"]).astype(int)
    unique_map["MAF"] = unique_map["snp_id"].map(f4a_lookup["MAF"]).astype(float)
    unique_map["maf_bin"] = unique_map["snp_id"].map(f4a_lookup["maf_bin"]).astype(int)
    same_chr = (unique_map["v1_chr"] == unique_map["v2_chr"])
    n_interchr = int((~same_chr).sum())
    unique_map["same_autosome"] = same_chr

    # Also check how many of Top 1% (500), Top 5% (2500), and 16 locked lead SNPs mapped uniquely
    top500_mapped = int((unique_map["global_rank"] <= 500).sum())
    top2500_mapped = int((unique_map["global_rank"] <= 2500).sum())
    loci16 = pd.read_csv(INP / "fig4_16_candidate_regions.tsv", sep="\t")
    leads_mapped = unique_map[unique_map["snp_id"].isin(set(loci16["lead_snp"]))]

    unique_map.to_csv(WORK / "panel50k_v1_to_v2_unique_1to1.tsv.gz", sep="\t", index=False)

    audit = {
        "source_assembly": "Oar_rambouillet_v1.0 (GCF_002742125.1)",
        "target_assembly": "ARS-UI_Ramb_v2.0 (GCF_016772045.1)",
        "chain_file": "GCF_002742125.1ToGCF_016772045.1.over.chain.gz (UCSC Assembly Hub)",
        "tool": "UCSC liftOver (linux.x86_64)",
        "n_input_snps": int(len(f4a)),
        "n_raw_liftover_mapped": int(n_raw_mapped),
        "n_unmapped": int(len(f4a) - n_raw_mapped),
        "n_removed_non_autosome_or_non_1bp": n_non_auto_or_len,
        "n_removed_duplicate_v1_id": n_dup_v1,
        "n_removed_duplicate_v2_coord": n_dup_v2,
        "n_unique_1to1_autosomal_mapped": int(len(unique_map)),
        "unique_1to1_mapping_rate": float(len(unique_map) / len(f4a)),
        "n_same_autosome_number": int(same_chr.sum()),
        "n_interchromosomal_remap": n_interchr,
        "top_1pct_500_mapped": top500_mapped,
        "top_5pct_2500_mapped": top2500_mapped,
        "locked_16_lead_snps_mapped": int(len(leads_mapped)),
    }
    (OUT / "liftover_v1_to_v2_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n=== Liftover Audit ===")
    print(json.dumps(audit, indent=2))


def main() -> None:
    num2acc_v1, acc2num_v1, _ = parse_assembly_report(REFS / "GCF_002742125.1_Oar_rambouillet_v1.0_assembly_report.txt")
    _, acc2num_v2, _ = parse_assembly_report(REFS / "GCF_016772045.1_ARS-UI_Ramb_v2.0_assembly_report.txt")
    assert len(num2acc_v1) == 26 and len(acc2num_v2) == 26
    f4a = pd.read_csv(INP / "fig4a_50k_panel_shap.tsv", sep="\t")
    assert len(f4a) == 50000
    run_part1_functional_annotation(f4a, acc2num_v1)
    run_part2_liftover(f4a, num2acc_v1, acc2num_v2)


if __name__ == "__main__":
    main()
