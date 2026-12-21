#!/usr/bin/env python3
"""Evaluate whether low pairwise Hudson FST predicts breed misidentification across 946 breed pairs
using ROC AUROC and a 100,000-permutation quadratic assignment procedure (QAP) matrix test.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def run_qap_auc_test(
    fst_mat: np.ndarray,
    conf_mat: np.ndarray,
    n_perm: int = 100000,
    seed: int = 20261010,
) -> dict:
    """Compute observed ROC AUROC and one-sided QAP permutation P value with +1 pseudocount."""
    n = fst_mat.shape[0]
    iu = np.triu_indices(n, k=1)
    score = -fst_mat[iu]
    sym_err = (conf_mat + conf_mat.T)[iu]
    y_obs = (sym_err > 0).astype(np.int8)

    obs_auc = float(roc_auc_score(y_obs, score))
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1, dtype=np.float64)
    # Tie-averaged ranks for exact Mann-Whitney U AUROC under fast permutations
    _, inv, cnts = np.unique(score, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        rank_df = pd.Series(score).rank(method="average").to_numpy(dtype=np.float64)
    else:
        rank_df = ranks

    n_pos = int(y_obs.sum())
    n_neg = len(y_obs) - n_pos
    denom = float(n_pos * n_neg)
    pos_const = n_pos * (n_pos + 1) / 2.0

    # Symmetric binary confusion matrix for simultaneous row/column QAP permutation
    bin_mat = ((conf_mat + conf_mat.T) > 0).astype(np.int8)
    lowest_decile_mask = np.zeros(len(score), dtype=bool)
    lowest_decile_mask[np.argsort(fst_mat[iu])[:95]] = True
    obs_d1 = int(y_obs[lowest_decile_mask].sum())

    rng = np.random.default_rng(seed)
    null_aucs = np.empty(n_perm, dtype=np.float64)
    null_d1 = np.empty(n_perm, dtype=np.int32)
    for i in range(n_perm):
        perm = rng.permutation(n)
        y_p = bin_mat[np.ix_(perm, perm)][iu]
        null_aucs[i] = (rank_df[y_p == 1].sum() - pos_const) / denom
        null_d1[i] = int(y_p[lowest_decile_mask].sum())

    ge_auc = int((null_aucs >= obs_auc).sum())
    ge_d1 = int((null_d1 >= obs_d1).sum())
    return {
        "n_pairs": len(score),
        "confused_pairs": n_pos,
        "observed_auroc": obs_auc,
        "null_auroc_max": float(null_aucs.max()),
        "qap_auc_ge": ge_auc,
        "qap_auc_one_sided_p": (ge_auc + 1.0) / (n_perm + 1.0),
        "lowest_decile_confused_pairs": obs_d1,
        "qap_d1_ge": ge_d1,
        "qap_d1_one_sided_p": (ge_d1 + 1.0) / (n_perm + 1.0),
        "n_permutations": n_perm,
        "seed": seed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="100,000-permutation QAP test for pairwise FST vs confusion.")
    ap.add_argument("--pairs-tsv", type=Path, required=True, help="946-pair table with Breed1, Breed2, Hudson_FST, 50K_mutual_errors, 10K_mutual_errors")
    ap.add_argument("--out-tsv", type=Path, default=Path("./outputs/02_classification_benchmark/qap_summary.tsv"))
    ap.add_argument("--n-perm", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=20261010)
    args = ap.parse_args()

    df = pd.read_csv(args.pairs_tsv, sep="\t")
    breeds = sorted(set(df["Breed1"]).union(df["Breed2"]))
    b2i = {b: i for i, b in enumerate(breeds)}
    n = len(breeds)

    fst_mat = np.zeros((n, n), dtype=np.float64)
    for r in df.itertuples(index=False):
        i, j = b2i[r.Breed1], b2i[r.Breed2]
        fst_mat[i, j] = fst_mat[j, i] = float(r.Hudson_FST)

    rows = []
    for label, col in [("50K_Logistic", "50K_mutual_errors"), ("10K_MLP", "10K_mutual_errors")]:
        cmat = np.zeros((n, n), dtype=np.int64)
        for r in df.itertuples(index=False):
            i, j = b2i[r.Breed1], b2i[r.Breed2]
            v = int(getattr(r, col))
            cmat[i, j] = cmat[j, i] = v
        res = run_qap_auc_test(fst_mat, cmat, n_perm=args.n_perm, seed=args.seed)
        res["model"] = label
        rows.append(res)

    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out_tsv, sep="\t", index=False)
    print(out[["model", "observed_auroc", "null_auroc_max", "qap_auc_one_sided_p", "lowest_decile_confused_pairs"]].to_string(index=False))


if __name__ == "__main__":
    main()
