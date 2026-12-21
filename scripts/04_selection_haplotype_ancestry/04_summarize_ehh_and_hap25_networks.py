#!/usr/bin/env python3
"""Summarize selscan v3.1.0 EHH decay curves (trapezoidal iHH to EHH = 0.05 cutoff,
polarized to target-enriched vs alternative alleles) and construct phased 25-SNP core
haplotype minimum spanning tree (MST) networks.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree


def integrate_ehh_to_cutoff(offsets_kb: np.ndarray, ehh_vals: np.ndarray, cutoff: float = 0.05) -> float:
    """Integrate EHH asymmetrically on both sides of 0 kb down to EHH = cutoff (trapezoidal rule)."""
    total_kb = 0.0
    for side in (-1, 1):
        if side < 0:
            m = offsets_kb <= 0.0
            d = np.abs(offsets_kb[m])[::-1]
            y = ehh_vals[m][::-1]
        else:
            m = offsets_kb >= 0.0
            d = offsets_kb[m]
            y = ehh_vals[m]
        if len(d) < 2:
            continue
        below = np.flatnonzero(y <= cutoff)
        if len(below) > 0:
            k = int(below[0])
            if k == 0:
                continue
            d_prev, d_curr = float(d[k - 1]), float(d[k])
            y_prev, y_curr = float(y[k - 1]), float(y[k])
            if y_prev > y_curr:
                frac = (y_prev - cutoff) / (y_prev - y_curr)
                d_cut = d_prev + frac * (d_curr - d_prev)
            else:
                d_cut = d_curr
            d_seg = np.append(d[:k], d_cut)
            y_seg = np.append(y[:k], cutoff)
        else:
            d_seg, y_seg = d, y
        total_kb += float(np.trapz(y_seg, d_seg))
    return total_kb


def select_25_core_snps(
    positions: np.ndarray,
    af_diff: np.ndarray,
    required_indices: list[int],
    n_target: int = 25,
    min_spacing_bp: int = 1000,
) -> np.ndarray:
    """Greedily select 25 core SNPs prioritizing required loci and highest |p_target - p_ref| with >=1 kb spacing."""
    selected = list(dict.fromkeys(int(i) for i in required_indices))
    order = np.argsort(af_diff)[::-1]
    for spacing in (min_spacing_bp, 0):
        for idx in order:
            idx = int(idx)
            if idx in selected:
                continue
            if spacing > 0 and any(abs(int(positions[idx]) - int(positions[s])) < spacing for s in selected):
                continue
            selected.append(idx)
            if len(selected) >= n_target:
                break
        if len(selected) >= n_target:
            break
    selected.sort(key=lambda i: int(positions[i]))
    return np.array(selected[:n_target], dtype=np.int64)


def build_hap25_mst(
    hap_strings: list[str],
    hap_breeds: list[str],
    lead_col: int,
    target_lead_allele: str,
    min_alt_count: int = 2,
    max_nodes: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Hamming-distance MST retaining all target-enriched nodes and frequent alternative nodes."""
    counts = Counter(hap_strings)
    by_hap_breed: dict[str, Counter] = defaultdict(Counter)
    for h, b in zip(hap_strings, hap_breeds):
        by_hap_breed[h][b] += 1

    retained = [
        h for h, c in counts.most_common()
        if (h[lead_col] == target_lead_allele) or (c >= min_alt_count)
    ][:max_nodes]

    # Sort by descending total copy number
    retained.sort(key=lambda h: (-counts[h], h))
    k = len(retained)
    arr = np.array([[int(ch) for ch in h] for h in retained], dtype=np.int8)
    dist = np.abs(arr[:, None, :] - arr[None, :, :]).sum(axis=2).astype(np.float64)
    mst = minimum_spanning_tree(dist).tocoo()

    nodes = []
    for i, h in enumerate(retained, 1):
        comp = ";".join(f"{b}:{cnt}" for b, cnt in by_hap_breed[h].most_common())
        nodes.append(
            {
                "node_id": f"H{i:02d}",
                "hap_count_total": counts[h],
                "carries_target_lead_allele": int(h[lead_col] == target_lead_allele),
                "haplotype_seq": h,
                "breed_composition": comp,
            }
        )
    edges = [
        {
            "source_node": f"H{int(r) + 1:02d}",
            "target_node": f"H{int(c) + 1:02d}",
            "hamming_dist": int(v),
        }
        for r, c, v in zip(mst.row, mst.col, mst.data)
    ]
    return pd.DataFrame(nodes), pd.DataFrame(edges)


def main() -> None:
    ap = argparse.ArgumentParser(description="Integrate a selscan --ehh output file down to EHH = 0.05.")
    ap.add_argument("--ehh-out", type=Path, required=True, help="selscan .ehh.<ID>.out file")
    ap.add_argument("--lead-pos", type=int, required=True, help="Lead SNP physical position (bp)")
    ap.add_argument("--target-is-alt", action="store_true", help="Set if target-enriched allele is ALT (derEHH)")
    args = ap.parse_args()

    df = pd.read_csv(args.ehh_out, sep=r"\s+")
    off_kb = (df["ppos"].to_numpy(dtype=np.float64) - float(args.lead_pos)) / 1000.0
    col_te = "derEHH" if args.target_is_alt else "ancEHH"
    col_alt = "ancEHH" if args.target_is_alt else "derEHH"
    ihh_te = integrate_ehh_to_cutoff(off_kb, df[col_te].to_numpy(dtype=np.float64), cutoff=0.05)
    ihh_alt = integrate_ehh_to_cutoff(off_kb, df[col_alt].to_numpy(dtype=np.float64), cutoff=0.05)
    ratio = ihh_te / max(ihh_alt, 1e-9)
    print(f"iHH_target_enriched = {ihh_te:.3f} kb, iHH_alternative = {ihh_alt:.3f} kb, ratio = {ratio:.2f}x")


if __name__ == "__main__":
    main()
