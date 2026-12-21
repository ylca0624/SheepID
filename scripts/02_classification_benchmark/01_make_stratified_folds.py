#!/usr/bin/env python3
"""Generate stratified five-fold cross-validation splits for 1,289 sheep across 44 breeds."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold


def stable_seed(*parts: object, base: int = 20260715) -> int:
    digest = hashlib.sha256("|".join([str(base), *[str(p) for p in parts]]).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Create stratified 5-fold CV splits.")
    ap.add_argument("--sample-sheet", type=Path, required=True, help="CSV/TSV with FID, IID, Breed")
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/02_classification_benchmark/folds"))
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260715)
    args = ap.parse_args()

    df = pd.read_csv(args.sample_sheet, sep="\t" if args.sample_sheet.suffix == ".tsv" else ",")
    if "FID" not in df.columns:
        df["FID"] = df["IID"]
    n_breeds = df["Breed"].nunique()

    rskf = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=1, random_state=args.seed)
    manifest, traces = [], []
    for idx, (tr, te) in enumerate(rskf.split(df["IID"], df["Breed"]), 1):
        name = f"rep01_fold{idx}"
        fdir = args.out_dir / name
        fdir.mkdir(parents=True, exist_ok=True)

        tr_df = df.iloc[tr][["FID", "IID", "Breed"]].copy()
        te_df = df.iloc[te][["FID", "IID", "Breed"]].copy()
        assert not (set(tr_df["IID"]) & set(te_df["IID"])), f"{name}: train/test overlap"
        assert tr_df["Breed"].nunique() == n_breeds and te_df["Breed"].nunique() == n_breeds

        tr_df.to_csv(fdir / "train.tsv", sep="\t", index=False)
        te_df.to_csv(fdir / "test.tsv", sep="\t", index=False)
        tr_df[["FID", "IID"]].to_csv(fdir / "train.keep", sep="\t", index=False, header=False)
        te_df[["FID", "IID"]].to_csv(fdir / "test.keep", sep="\t", index=False, header=False)

        meta = {
            "name": name,
            "fold": idx,
            "n_train": len(tr_df),
            "n_test": len(te_df),
            "seed": stable_seed(name, base=args.seed),
        }
        (fdir / "fold.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest.append(meta)
        traces.append(te_df[["IID", "Breed"]].assign(fold=idx, split_id=name))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest).to_csv(args.out_dir / "fold_manifest.tsv", sep="\t", index=False)
    pd.concat(traces, ignore_index=True).to_csv(args.out_dir / "oof_assignment_trace.tsv", sep="\t", index=False)
    print(f"Created {args.n_splits} stratified folds covering {len(df)} sheep across {n_breeds} breeds.")


if __name__ == "__main__":
    main()
