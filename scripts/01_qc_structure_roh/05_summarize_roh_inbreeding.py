#!/usr/bin/env python3
"""Summarize individual- and breed-level genomic inbreeding (F_ROH) across length classes
(0.5-1 Mb, 1-2 Mb, >=2 Mb, and >=5 Mb) using the Oar_rambouillet_v1.0 autosomal denominator
(2,655,679,915 bp), with Kruskal-Wallis and Holm-adjusted pairwise Mann-Whitney U tests.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

AUTOSOME_LEN_BP = 2_655_679_915  # Oar_rambouillet_v1.0 (GCF_002742125.1) chr1-26


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize length-stratified F_ROH from PLINK .hom files.")
    ap.add_argument("--roh-dir", type=Path, required=True, help="Directory with chr1.hom .. chr26.hom")
    ap.add_argument("--sample-sheet", type=Path, required=True, help="Sample table with IID, Breed, Breeding_system")
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/01_qc_structure_roh"))
    args = ap.parse_args()

    meta = pd.read_csv(args.sample_sheet, sep="\t" if args.sample_sheet.suffix == ".tsv" else ",")
    frames = []
    for chr_i in range(1, 27):
        hom = args.roh_dir / f"chr{chr_i}.hom"
        if hom.exists():
            df = pd.read_csv(hom, sep=r"\s+", usecols=["IID", "CHR", "POS1", "POS2", "KB"])
            frames.append(df)
    all_roh = pd.concat(frames, ignore_index=True)
    all_roh["IID"] = all_roh["IID"].astype(str)
    all_roh["LEN_BP"] = (all_roh["POS2"] - all_roh["POS1"] + 1).astype(np.float64)
    all_roh["LEN_MB"] = all_roh["LEN_BP"] / 1e6

    bins = {
        "FROH_total": all_roh["LEN_MB"] >= 0.5,
        "FROH_0.5_1Mb": (all_roh["LEN_MB"] >= 0.5) & (all_roh["LEN_MB"] < 1.0),
        "FROH_1_2Mb": (all_roh["LEN_MB"] >= 1.0) & (all_roh["LEN_MB"] < 2.0),
        "FROH_ge2Mb": all_roh["LEN_MB"] >= 2.0,
        "FROH_ge5Mb": all_roh["LEN_MB"] >= 5.0,
    }

    ind = meta[["IID", "Breed", "Breeding_system"]].copy()
    ind["IID"] = ind["IID"].astype(str)
    for col, mask in bins.items():
        s = all_roh.loc[mask].groupby("IID")["LEN_BP"].sum() / AUTOSOME_LEN_BP
        ind[col] = ind["IID"].map(s).fillna(0.0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ind.to_csv(args.out_dir / "individual_froh_4class.tsv", sep="\t", index=False)

    breed = (
        ind.groupby(["Breed", "Breeding_system"], as_index=False)
        .agg(
            n=("IID", "size"),
            FROH_total=("FROH_total", "mean"),
            FROH_0_5_1Mb=("FROH_0.5_1Mb", "mean"),
            FROH_1_2Mb=("FROH_1_2Mb", "mean"),
            FROH_ge2Mb=("FROH_ge2Mb", "mean"),
            FROH_ge5Mb=("FROH_ge5Mb", "mean"),
        )
    )
    breed.to_csv(args.out_dir / "breed_froh_4class.tsv", sep="\t", index=False)

    systems = ["Specialized_commercial", "Chinese_cultivated", "Local"]
    stat_rows = []
    for metric in ("FROH_total", "FROH_0_5_1Mb", "FROH_1_2Mb", "FROH_ge2Mb"):
        vals = [breed.loc[breed["Breeding_system"] == s, metric].to_numpy(dtype=float) for s in systems]
        h_stat, kw_p = kruskal(*vals)
        pairs = list(combinations(systems, 2))
        raw_ps = []
        for s1, s2 in pairs:
            v1 = breed.loc[breed["Breeding_system"] == s1, metric].to_numpy(dtype=float)
            v2 = breed.loc[breed["Breeding_system"] == s2, metric].to_numpy(dtype=float)
            _, p = mannwhitneyu(v1, v2, alternative="two-sided")
            raw_ps.append(float(p))
        adj_ps = multipletests(raw_ps, method="holm")[1]
        for (s1, s2), rp, ap_v in zip(pairs, raw_ps, adj_ps):
            stat_rows.append(
                {
                    "metric": metric,
                    "kw_H": float(h_stat),
                    "kw_P": float(kw_p),
                    "group1": s1,
                    "group2": s2,
                    "mwu_P_raw": rp,
                    "mwu_P_holm": float(ap_v),
                }
            )
    pd.DataFrame(stat_rows).to_csv(args.out_dir / "froh_breeding_system_tests.tsv", sep="\t", index=False)
    print(f"Saved individual ({len(ind)}), breed ({len(breed)}), and system-level F_ROH tables.")


if __name__ == "__main__":
    main()
