#!/usr/bin/env python3
"""Estimate genome-wide 1-Mb local East Friesian ancestry proportions (alpha_EFR) in DairyMeade
sheep using unbiased f2 statistics on the 1,873,465 LD-pruned autosomal SNP set (Methods 2.5).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_classification_benchmark"))
from genotype_io import BedMatrix


def pop_freq_and_var(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-SNP allele frequency p and finite-sample variance correction p(1-p)/(n_chr - 1)."""
    called = np.isfinite(X)
    n_chr = 2.0 * called.sum(axis=0).astype(np.float64)
    ac = np.nansum(X, axis=0, dtype=np.float64)
    p = np.divide(ac, n_chr, out=np.full(X.shape[1], np.nan), where=n_chr >= 2.0)
    var = np.divide(p * (1.0 - p), n_chr - 1.0, out=np.full(X.shape[1], np.nan), where=n_chr >= 2.0)
    return p, var


def unbiased_f2(p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray) -> np.ndarray:
    return (p1 - p2) ** 2 - v1 - v2


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute 1-Mb unbiased f2 local ancestry for DairyMeade sheep.")
    ap.add_argument("--structure-bfile", type=Path, required=True, help="1.87M LD-pruned PLINK BED prefix")
    ap.add_argument("--sample-sheet", type=Path, required=True, help="Sample metadata table with IID and Breed")
    ap.add_argument("--out-tsv", type=Path, default=Path("./outputs/04_selection_haplotype_ancestry/dairymeade_1mb_unbiased_f2.tsv"))
    ap.add_argument("--min-snps", type=int, default=20)
    args = ap.parse_args()

    meta = pd.read_csv(args.sample_sheet, sep="\t" if args.sample_sheet.suffix == ".tsv" else ",")
    meta["IID"] = meta["IID"].astype(str)
    meta["Breed"] = meta["Breed"].astype(str)

    dme_ids = meta.loc[meta["Breed"].str.contains("DairyMeade", case=False), "IID"].tolist()
    efr_ids = meta.loc[meta["Breed"].str.contains("East Friesian", case=False), "IID"].tolist()
    mat_ids = meta.loc[
        meta["Breed"].str.contains("Coopworth|Romney", case=False, regex=True), "IID"
    ].tolist()

    bm = BedMatrix(args.structure_bfile)
    idx_dme = bm.sample_indices(dme_ids)
    idx_efr = bm.sample_indices(efr_ids)
    idx_mat = bm.sample_indices(mat_ids)

    bim = bm.bim.copy()
    bim["win_id"] = (bim["POS"].to_numpy(dtype=np.int64) - 1) // 1_000_000
    bim["var_idx"] = np.arange(len(bim), dtype=np.int64)

    rows = []
    for (chrom, wid), grp in bim.groupby(["CHR", "win_id"], sort=False):
        if len(grp) < args.min_snps:
            continue
        v_idx = grp["var_idx"].to_numpy(dtype=np.int64)
        p_d, v_d = pop_freq_and_var(bm.read(idx_dme, v_idx, dtype=np.float32))
        p_e, v_e = pop_freq_and_var(bm.read(idx_efr, v_idx, dtype=np.float32))
        p_m, v_m = pop_freq_and_var(bm.read(idx_mat, v_idx, dtype=np.float32))

        f2_dm = float(np.nanmean(unbiased_f2(p_d, v_d, p_m, v_m)))
        f2_em = float(np.nanmean(unbiased_f2(p_e, v_e, p_m, v_m)))
        f2_de = float(np.nanmean(unbiased_f2(p_d, v_d, p_e, v_e)))
        alpha_efr = (f2_dm + f2_em - f2_de) / (2.0 * f2_em) if f2_em > 1e-5 else np.nan
        rows.append(
            {
                "chr": str(chrom),
                "start_bp": int(wid) * 1_000_000 + 1,
                "end_bp": (int(wid) + 1) * 1_000_000,
                "n_snps": len(grp),
                "f2_dme_coorom": f2_dm,
                "f2_efr_coorom": f2_em,
                "f2_dme_efr": f2_de,
                "alpha_efr_unbiased": float(alpha_efr),
            }
        )

    out_df = pd.DataFrame(rows)
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_tsv, sep="\t", index=False)
    print(f"Computed {len(out_df)} 1-Mb windows; median alpha_EFR = {out_df['alpha_efr_unbiased'].median()*100:.2f}%")


if __name__ == "__main__":
    main()
