#!/usr/bin/env python3
"""Compute per-breed observed heterozygosity (Ho), expected heterozygosity (He),
sample-size-adjusted expected heterozygosity (unbiased He = 2n / (2n - 1) * He),
breeding-system Kruskal-Wallis / Mann-Whitney U tests, and 1 - IBS nearest-neighbor matching.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu


def compute_breed_heterozygosity(
    geno_chunk_iter,
    breed_indices: np.ndarray,
    n_breeds: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate Ho, He, and unbiased He across chunks of SNP dosages (0/1/2/NaN)."""
    ho_sum = np.zeros(n_breeds, dtype=np.float64)
    he_sum = np.zeros(n_breeds, dtype=np.float64)
    he_unb_sum = np.zeros(n_breeds, dtype=np.float64)
    n_valid = np.zeros(n_breeds, dtype=np.int64)

    for X in geno_chunk_iter:
        for b in range(n_breeds):
            sub = X[breed_indices == b]
            called = np.isfinite(sub)
            n = called.sum(axis=0).astype(np.float64)
            valid = n > 0
            if not np.any(valid):
                continue
            nv = n[valid]
            het = (sub[:, valid] == 1.0).sum(axis=0).astype(np.float64)
            alt = np.nansum(sub[:, valid], axis=0, dtype=np.float64)
            p = alt / (2.0 * nv)
            ho = het / nv
            he = 2.0 * p * (1.0 - p)
            he_unb = np.where(nv > 1.0, he * (2.0 * nv) / (2.0 * nv - 1.0), np.nan)
            ho_sum[b] += float(np.sum(ho))
            he_sum[b] += float(np.sum(he))
            he_unb_sum[b] += float(np.nansum(he_unb))
            n_valid[b] += int(valid.sum())

    return (
        ho_sum / np.maximum(n_valid, 1),
        he_sum / np.maximum(n_valid, 1),
        he_unb_sum / np.maximum(n_valid, 1),
        n_valid,
    )


def evaluate_ibs_nearest_neighbors(
    mdist_path: Path,
    mdist_id_path: Path,
    sample_sheet_path: Path,
    out_dir: Path,
) -> None:
    """Compute same-breed 1 - IBS nearest-neighbor match rate (excluding self)."""
    mat = np.loadtxt(mdist_path, dtype=np.float64)
    ids = pd.read_csv(mdist_id_path, sep=r"\s+", header=None, names=["FID", "IID"], dtype=str)
    meta = pd.read_csv(sample_sheet_path, sep="\t" if sample_sheet_path.suffix == ".tsv" else ",")
    iid_to_breed = dict(zip(meta["IID"].astype(str), meta["Breed"].astype(str)))

    breeds = np.array([iid_to_breed[i] for i in ids["IID"]], dtype=object)
    z = mat.copy()
    np.fill_diagonal(z, np.inf)
    nn_idx = np.argmin(z, axis=1)
    nn_dist = z[np.arange(len(z)), nn_idx]
    ties = (np.abs(z - nn_dist[:, None]) <= 1e-12).sum(axis=1)

    nn_breed = breeds[nn_idx]
    same = nn_breed == breeds
    ind_df = pd.DataFrame(
        {
            "IID": ids["IID"],
            "Breed": breeds,
            "NN_IID": ids["IID"].to_numpy()[nn_idx],
            "NN_Breed": nn_breed,
            "NN_1minusIBS": nn_dist,
            "Same_breed_match": same,
            "Tie_count": ties,
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ind_df.to_csv(out_dir / "ibs_nearest_neighbor_individual.tsv", sep="\t", index=False)

    breed_df = (
        ind_df.groupby("Breed", as_index=False)
        .agg(n=("IID", "size"), matched=("Same_breed_match", "sum"))
        .assign(match_rate=lambda d: d["matched"] / d["n"])
    )
    breed_df.to_csv(out_dir / "ibs_nearest_neighbor_by_breed.tsv", sep="\t", index=False)
    print(f"Overall 1 - IBS same-breed match: {int(same.sum())}/{len(same)} ({same.mean()*100:.2f}%)")


def test_breeding_system_diversity(breed_table_path: Path) -> None:
    """Run Kruskal-Wallis and local-vs-commercial Mann-Whitney U tests on Ho and unbiased He."""
    df = pd.read_csv(breed_table_path, sep="\t")
    for metric in ("Ho", "He_unbiased"):
        groups = [g[metric].to_numpy(dtype=float) for _, g in df.groupby("Breeding_system")]
        h_stat, kw_p = kruskal(*groups)
        loc = df.loc[df["Breeding_system"] == "Local", metric].to_numpy(dtype=float)
        com = df.loc[df["Breeding_system"] == "Specialized_commercial", metric].to_numpy(dtype=float)
        _, mwu_p = mannwhitneyu(loc, com, alternative="two-sided")
        print(f"{metric}: KW H={h_stat:.4f}, P={kw_p:.4g}; Local vs Commercial MWU P={mwu_p:.4g}")


def main() -> None:
    ap = argparse.ArgumentParser(description="1 - IBS nearest-neighbor matching and diversity tests.")
    ap.add_argument("--mdist", type=Path, help="PLINK 1.9 square 1 - IBS .mdist file")
    ap.add_argument("--mdist-id", type=Path, help="PLINK 1.9 .mdist.id file")
    ap.add_argument("--sample-sheet", type=Path, help="Sample metadata table with IID and Breed")
    ap.add_argument("--breed-diversity-tsv", type=Path, help="Breed-level Ho/He_unbiased table")
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/01_qc_structure_roh"))
    args = ap.parse_args()

    if args.mdist and args.mdist_id and args.sample_sheet:
        evaluate_ibs_nearest_neighbors(args.mdist, args.mdist_id, args.sample_sheet, args.out_dir)
    if args.breed_diversity_tsv:
        test_breeding_system_diversity(args.breed_diversity_tsv)


if __name__ == "__main__":
    main()
