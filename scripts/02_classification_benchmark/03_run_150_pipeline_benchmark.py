#!/usr/bin/env python3
"""Evaluate the 150-pipeline factorial cross-validation benchmark
(6 marker-selection methods x 5 classifiers x 5 SNP panel sizes: 1K, 5K, 10K, 20K, 50K)
using inner 3-fold stratified hyperparameter tuning maximizing Macro-F1.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from classifier_models import fit_with_compact_tuning
from genotype_io import BedMatrix

SELECTORS = ["Random", "Global_WC_FST", "PCA_weight", "Informativeness", "MI", "OvR_AFContrast"]
MODELS = ["Logistic_L2", "MLP_Shallow", "LightGBM", "XGBoost", "ExtraTrees"]
DENSITIES = [1000, 5000, 10000, 20000, 50000]


def default_tuning_config(seed: int = 20260715) -> dict:
    """Exact inner 3-fold tuning grids used in the paper (Methods 2.3)."""
    return {
        "compact_tuning": {
            "inner_folds": 3,
            "seed": seed,
            "grids": {
                "Logistic_L2": {
                    "weight_mode": "class_weight",
                    "candidates": [
                        {"C": 0.1, "max_iter": 5000},
                        {"C": 1.0, "max_iter": 5000},
                    ],
                },
                "MLP_Shallow": {
                    "weight_mode": "loss_weight",
                    "candidates": [
                        {"hidden": [256, 64], "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-4, "epochs": 120, "patience": 12},
                        {"hidden": [512, 128], "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-4, "epochs": 120, "patience": 12},
                    ],
                },
                "LightGBM": {
                    "weight_mode": "sample_weight",
                    "max_n_estimators": 2000,
                    "early_stopping_rounds": 50,
                    "candidates": [
                        {"num_leaves": 31, "min_child_samples": 30, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0},
                        {"num_leaves": 63, "min_child_samples": 10, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0},
                    ],
                },
                "XGBoost": {
                    "weight_mode": "sample_weight",
                    "max_n_estimators": 2000,
                    "early_stopping_rounds": 50,
                    "candidates": [
                        {"max_depth": 4, "min_child_weight": 5, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0},
                        {"max_depth": 6, "min_child_weight": 1, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0},
                    ],
                },
                "ExtraTrees": {
                    "weight_mode": "class_weight",
                    "candidates": [
                        {"n_estimators": 800, "max_features": "sqrt", "min_samples_leaf": 2},
                        {"n_estimators": 800, "max_features": 0.1, "min_samples_leaf": 1},
                    ],
                },
            },
        }
    }


def top2_accuracy(y_true: np.ndarray, probs: np.ndarray) -> float:
    top2 = np.argsort(probs, axis=1)[:, -2:]
    return float(np.mean([yt in row for yt, row in zip(y_true, top2)]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 150-pipeline stratified 5-fold CV benchmark.")
    ap.add_argument("--baseline-bfile", type=Path, required=True)
    ap.add_argument("--folds-dir", type=Path, required=True)
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/02_classification_benchmark/results"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260715)
    args = ap.parse_args()

    cfg = default_tuning_config(seed=args.seed)
    bm = BedMatrix(args.baseline_bfile)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    for selector in SELECTORS:
        for model_name in MODELS:
            for density in DENSITIES:
                oof_true, oof_pred, oof_prob = [], [], []
                for fold_i in range(1, 6):
                    fname = f"rep01_fold{fold_i}"
                    tr_df = pd.read_csv(args.folds_dir / fname / "train.tsv", sep="\t")
                    te_df = pd.read_csv(args.folds_dir / fname / "test.tsv", sep="\t")
                    ranked = pd.read_csv(args.scores_dir / fname / f"ranked_{selector}.tsv", sep="\t")
                    snps = ranked["SNP"].astype(str).head(density).tolist()

                    classes = np.array(sorted(tr_df["Breed"].astype(str).unique()), dtype=object)
                    c2i = {c: i for i, c in enumerate(classes)}
                    y_tr = np.array([c2i[b] for b in tr_df["Breed"].astype(str)], dtype=np.int64)
                    y_te = np.array([c2i[b] for b in te_df["Breed"].astype(str)], dtype=np.int64)

                    v_idx = bm.variant_indices(snps)
                    X_tr = bm.read(sample_idx=bm.sample_indices(tr_df["IID"].tolist()), variant_idx=v_idx)
                    X_te = bm.read(sample_idx=bm.sample_indices(te_df["IID"].tolist()), variant_idx=v_idx)

                    pipe, _ = fit_with_compact_tuning(
                        X_tr, y_tr, classes, model_name, cfg, threads=args.threads, seed=args.seed + fold_i
                    )
                    probs = pipe.predict_proba(X_te)
                    preds = np.argmax(probs, axis=1)

                    fold_rows.append(
                        {
                            "selector": selector,
                            "model": model_name,
                            "density": density,
                            "fold": fold_i,
                            "accuracy": float(accuracy_score(y_te, preds)),
                            "top2_accuracy": top2_accuracy(y_te, probs),
                            "macro_f1": float(f1_score(y_te, preds, average="macro")),
                            "weighted_f1": float(f1_score(y_te, preds, average="weighted")),
                        }
                    )
                    oof_true.append(y_te)
                    oof_pred.append(preds)
                    oof_prob.append(probs)

                yt_all = np.concatenate(oof_true)
                yp_all = np.concatenate(oof_pred)
                pr_all = np.vstack(oof_prob)
                print(
                    f"{selector:16s} | {model_name:12s} | {density:5d} | "
                    f"Acc={accuracy_score(yt_all, yp_all):.4f} | "
                    f"Top2={top2_accuracy(yt_all, pr_all):.4f} | "
                    f"Macro-F1={f1_score(yt_all, yp_all, average='macro'):.4f}"
                )

    pd.DataFrame(fold_rows).to_csv(args.out_dir / "fold_level_metrics_750_tasks.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
