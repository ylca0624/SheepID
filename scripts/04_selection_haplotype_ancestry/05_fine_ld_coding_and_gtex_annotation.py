#!/usr/bin/env python3
"""Extract fine-scale LD variants (r^2 >= 0.50 within +/-500 kb or +/-1 Mb) around prioritized
lead SNPs from the 42.20M baseline SNP set, predict CDS coding consequences on Oar_rambouillet_v1.0
RefSeq Annotation Release 103, and match liftOver ARS-UI_Ramb_v2.0 positions to SheepGTEx v0.
"""
from __future__ import annotations

import argparse
import gzip
import subprocess
from pathlib import Path
import pandas as pd

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
COMP = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def extract_fine_ld_plink(
    bfile: Path,
    lead_snp: str,
    window_kb: int,
    out_prefix: Path,
    keep_samples: Path | None = None,
    plink19: str = "plink",
    threads: int = 4,
) -> Path:
    """Compute r^2 >= 0.50 around a lead SNP using PLINK 1.9 (--sheep)."""
    cmd = [
        plink19, "--sheep", "--bfile", str(bfile),
        "--r2", "gz", "--ld-snp", lead_snp,
        "--ld-window-kb", str(window_kb),
        "--ld-window", "999999",
        "--ld-window-r2", "0.5",
        "--threads", str(threads),
        "--out", str(out_prefix),
    ]
    if keep_samples is not None:
        cmd.extend(["--keep", str(keep_samples)])
    subprocess.run(cmd, check=True)
    return Path(f"{out_prefix}.ld.gz")


def translate_cds_substitution(cds_seq: str, cds_offset0: int, ref_base: str, alt_base: str, strand: str) -> tuple[str, str]:
    """Classify a single-nucleotide CDS substitution as missense, synonymous, stop_gained, or stop_lost."""
    codon_idx = cds_offset0 // 3
    pos_in_codon = cds_offset0 % 3
    if codon_idx * 3 + 3 > len(cds_seq):
        return "coding_incomplete", ""
    ref_codon = cds_seq[codon_idx * 3 : codon_idx * 3 + 3].upper()
    b_alt = revcomp(alt_base) if strand == "-" else alt_base.upper()
    alt_codon = ref_codon[:pos_in_codon] + b_alt + ref_codon[pos_in_codon + 1 :]
    aa_ref = CODON_TABLE.get(ref_codon, "X")
    aa_alt = CODON_TABLE.get(alt_codon, "X")
    aa_change = f"p.{aa_ref}{codon_idx + 1}{aa_alt}"
    if aa_ref == aa_alt:
        return "synonymous_variant", aa_change
    if aa_alt == "*":
        return "stop_gained", aa_change
    if aa_ref == "*":
        return "stop_lost", aa_change
    return "missense_variant", aa_change


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract fine-scale LD variants around candidate lead SNPs.")
    ap.add_argument("--bfile", type=Path, required=True, help="42.20M baseline PLINK BED prefix")
    ap.add_argument("--lead-snp", type=str, required=True, help="Lead SNP ID (CHR:POS:REF:ALT)")
    ap.add_argument("--window-kb", type=int, default=550, help="Window radius in kb (550 for +/-500 kb; 1100 for +/-1 Mb)")
    ap.add_argument("--keep-samples", type=Path, default=None, help="Optional target-lineage sample keep file")
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--plink19", type=str, default="plink")
    args = ap.parse_args()

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ld_gz = extract_fine_ld_plink(args.bfile, args.lead_snp, args.window_kb, args.out_prefix, args.keep_samples, args.plink19)
    with gzip.open(ld_gz, "rt", encoding="utf-8") as fh:
        df = pd.read_csv(fh, sep=r"\s+")
    print(f"Extracted {len(df)} variants in LD (r^2 >= 0.50) with {args.lead_snp} -> {ld_gz}")


if __name__ == "__main__":
    main()
