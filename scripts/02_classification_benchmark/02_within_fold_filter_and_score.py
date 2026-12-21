#!/usr/bin/env python3
"""Within-fold genotype filtering, LD pruning, and six-method marker ranking.

Implements zero-leakage training-fold SNP filtering (--geno 0.01 --maf 0.005),
LD pruning (--indep-pairwise 50 10 0.2), and streaming evaluation of all six
marker-selection methods: OvR-AFContrast (alphabetical 44-breed round-robin),
Global WC FST, PCA weight (top 20 PCs), Informativeness (In), balanced MI, and Random.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

from genotype_io import BedMatrix
from marker_scoring import (
    balanced_genotype_mi,
    global_wc_fst,
    informativeness_equal_prior,
    ovr_afcontrast,
    pca_weight_score,
    random_selector_scores,
)


def stable_seed(*parts: object, base: int = 20260715) -> int:
    digest = hashlib.sha256("|".join([str(base), *[str(p) for p in parts]]).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


def run_within_fold_plink_qc(
    baseline_bfile: Path,
    train_keep: Path,
    work_dir: Path,
    plink2: str = "plink2",
    threads: int = 16,
) -> tuple[Path, Path]:
    """Filter SNPs and compute training-fold PCA strictly inside the training fold."""
    work_dir.mkdir(parents=True, exist_ok=True)
    elig = work_dir / "train_eligible"
    ld_out = work_dir / "train_ld"
    cand = work_dir / "train_candidates"
    pca_out = work_dir / "train_pca20"

    subprocess.run(
        [
            plink2, "--chr-set", "26", "--allow-extra-chr",
            "--bfile", str(baseline_bfile), "--keep", str(train_keep),
            "--geno", "0.01", "--maf", "0.005", "--make-bed",
            "--threads", str(threads), "--out", str(elig),
        ],
        check=True,
    )
    subprocess.run(
        [
            plink2, "--chr-set", "26", "--allow-extra-chr",
            "--bfile", str(elig), "--indep-pairwise", "50", "10", "0.2",
            "--threads", str(threads), "--out", str(ld_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            plink2, "--chr-set", "26", "--allow-extra-chr",
            "--bfile", str(elig), "--extract", f"{ld_out}.prune.in",
            "--make-bed", "--threads", str(threads), "--out", str(cand),
        ],
        check=True,
    )
    subprocess.run(
        [
            plink2, "--chr-set", "26", "--allow-extra-chr",
            "--bfile", str(cand), "--pca", "20", "approx",
            "--threads", str(threads), "--out", str(pca_out),
        ],
        check=True,
    )
    return cand, pca_out


def ovr_round_robin_rank(
    snp_ids: np.ndarray,
    ovr_scores: np.ndarray,
    classes: np.ndarray,
    per_breed_keep: int = 10000,
    target_unique: int = 100000,
) -> list[str]:
    """Alphabetical 44-breed round-robin selection with deduplication for OvR-AFContrast."""
    per_breed_lists: list[list[int]] = []
    for ci in range(len(classes)):
        s = ovr_scores[ci]
        valid = np.flatnonzero(np.isfinite(s))
        order = valid[np.argsort(s[valid])[::-1][:per_breed_keep]]
        per_breed_lists.append(order.tolist())

    selected: list[str] = []
    seen: set[int] = set()
    max_depth = max((len(lst) for lst in per_breed_lists), default=0)
    for rank_i in range(max_depth):
        for lst in per_breed_lists:
            if rank_i < len(lst):
                idx = lst[rank_i]
                if idx not in seen:
                    seen.add(idx)
                    selected.append(str(snp_ids[idx]))
                    if len(selected) >= target_unique:
                        return selected
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Within-fold SNP filtering and six-method scoring.")
    ap.add_argument("--baseline-bfile", type=Path, required=True)
    ap.add_argument("--fold-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--plink2", type=str, default="plink2")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--top-k", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=20260715)
    args = ap.parse_args()

    train_df = pd.read_csv(args.fold_dir / "train.tsv", sep="\t")
    cand_bfile, pca_prefix = run_within_fold_plink_qc(
        args.baseline_bfile, args.fold_dir / "train.keep", args.out_dir / "plink_tmp",
        plink2=args.plink2, threads=args.threads,
    )

    bm = BedMatrix(cand_bfile)
    s_idx = bm.sample_indices(train_df["IID"].tolist())
    y = train_df["Breed"].astype(str).to_numpy()
    classes = np.array(sorted(np.unique(y)), dtype=object)
    snp_ids = bm.bim["SNP"].astype(str).to_numpy()
    n_var = len(snp_ids)

    evec = pd.read_csv(f"{pca_prefix}.eigenvec", sep=r"\s+")
    evec = evec.set_index("IID").loc[train_df["IID"].astype(str)]
    pcs = evec[[f"PC{i}" for i in range(1, 21)]].to_numpy(dtype=np.float64)
    evals = np.loadtxt(f"{pca_prefix}.eigenval", dtype=np.float64)[:20]
    weights = evals / np.sum(evals)

    sc_fst = np.full(n_var, np.nan, dtype=np.float64)
    sc_in = np.full(n_var, np.nan, dtype=np.float64)
    sc_mi = np.full(n_var, np.nan, dtype=np.float64)
    sc_pca = np.full(n_var, np.nan, dtype=np.float64)
    ovr_top_idx: list[list[tuple[float, int]]] = [[] for _ in range(len(classes))]

    for start in range(0, n_var, args.chunk_size):
        end = min(n_var, start + args.chunk_size)
        v_idx = np.arange(start, end, dtype=np.int64)
        X = bm.read(sample_idx=s_idx, variant_idx=v_idx, dtype=np.float32)
        sc_fst[start:end] = global_wc_fst(X, y, classes)
        sc_in[start:end] = informativeness_equal_prior(X, y, classes)
        sc_mi[start:end] = balanced_genotype_mi(X, y, classes)
        sc_pca[start:end] = pca_weight_score(X, pcs, weights)
        ovr_mat, _, _ = ovr_afcontrast(X, y, classes, focus_callrate=0.80, rest_callrate=0.99)
        for ci in range(len(classes)):
            valid = np.flatnonzero(np.isfinite(ovr_mat[ci]))
            for lv in valid:
                ovr_top_idx[ci].append((float(ovr_mat[ci, lv]), start + int(lv)))

    sc_rand = random_selector_scores(n_var, seed=stable_seed(args.fold_dir.name, "random", base=args.seed))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in [
        ("Global_WC_FST", sc_fst),
        ("Informativeness", sc_in),
        ("MI", sc_mi),
        ("PCA_weight", sc_pca),
        ("Random", sc_rand),
    ]:
        valid = np.flatnonzero(np.isfinite(arr))
        top_idx = valid[np.argsort(arr[valid])[::-1][:args.top_k]]
        pd.DataFrame({"rank": np.arange(1, len(top_idx) + 1), "SNP": snp_ids[top_idx], "score": arr[top_idx]}).to_csv(
            args.out_dir / f"ranked_{name}.tsv", sep="\t", index=False
        )

    # Round-robin for OvR-AFContrast across 44 alphabetically ordered breeds
    per_breed_lists = []
    for ci in range(len(classes)):
        ovr_top_idx[ci].sort(key=lambda t: t[0], reverse=True)
        per_breed_lists.append([idx for _, idx in ovr_top_idx[ci][:10000]])

    selected, seen = [], set()
    max_depth = max((len(lst) for lst in per_breed_lists), default=0)
    for rank_i in range(max_depth):
        for lst in per_breed_lists:
            if rank_i < len(lst) and lst[rank_i] not in seen:
                seen.add(lst[rank_i])
                selected.append(str(snp_ids[lst[rank_i]]))
                if len(selected) >= args.top_k:
                    break
        if len(selected) >= args.top_k:
            break

    pd.DataFrame({"rank": np.arange(1, len(selected) + 1), "SNP": selected}).to_csv(
        args.out_dir / "ranked_OvR_AFContrast.tsv", sep="\t", index=False
    )
    print(f"Completed within-fold ranking for {args.fold_dir.name} ({n_var:,} LD-pruned candidates).")


if __name__ == "__main__":
    main()
