#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
from scipy.stats import rankdata, spearmanr
import numpy as np
import pandas as pd
import joblib
from bed_reader import open_bed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_classification_benchmark'))

MDIR = Path(os.environ.get('MODEL_DIR', './outputs/02_classification_benchmark/final_50k_logistic'))
WDIR = Path(os.environ.get('WORK_DIR', './outputs/03_shap_enrichment'))
INP = WDIR / 'inputs'
OUT = WDIR / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)

pipe = joblib.load(MDIR / 'model.joblib')
classes = np.load(MDIR / 'classes.npy', allow_pickle=True).astype(str)
snp_order = np.load(MDIR / 'panel_snp_order.npy', allow_pickle=True).astype(str)
coef = np.asarray(pipe.model.coef_, dtype=np.float64)        # (44, 50000)
imp_mean = np.asarray(pipe.impute_mean, dtype=np.float64)    # (50000,)
sc_mean = np.asarray(pipe.scale_mean, dtype=np.float64)      # (50000,)
sc_std = np.asarray(pipe.scale_std, dtype=np.float64)        # (50000,)

# Read final_panel.bed and align to snp_order + sample sheet
bed = open_bed(str(MDIR / 'final_panel.bed'))
iids = np.asarray(bed.iid, dtype=str)
sids = np.asarray(bed.sid, dtype=str)
X_raw = bed.read(dtype=np.float64)  # (1289, 50000), bed_reader counts A1 or A2? Let's verify against Fig4A!

# Align columns to snp_order
if not np.array_equal(sids, snp_order):
    sid_to_idx = {s: i for i, s in enumerate(sids)}
    col_idx = np.array([sid_to_idx[s] for s in snp_order], dtype=int)
    X_raw = X_raw[:, col_idx]
    sids = sids[col_idx]

# Check dosage orientation using impute_mean (check X_raw vs 2 - X_raw)
m_raw = np.nanmean(X_raw, axis=0)
diff_as_is = np.max(np.abs(m_raw - imp_mean))
diff_flip = np.max(np.abs((2.0 - m_raw) - imp_mean))
print(f'mean diff as_is={diff_as_is:.6e}, flip={diff_flip:.6e}')
if diff_flip < diff_as_is:
    X = 2.0 - X_raw
    dosage_note = '2 - bed_reader (matches TRAIN_A2 / impute_mean)'
else:
    X = X_raw
    dosage_note = 'bed_reader as_is'

# Impute and standardize exactly as FittedPipeline
nan_mask = np.isnan(X)
if nan_mask.any():
    X = np.where(nan_mask, imp_mean[None, :], X)
Z = (X - sc_mean[None, :]) / sc_std[None, :]  # (1289, 50000)

# Load sample labels
meta = pd.read_csv(INP / 'reference_sample_sheet_1289_44breed.csv')
iid_col = 'IID' if 'IID' in meta.columns else meta.columns[0]
breed_col = 'Breed' if 'Breed' in meta.columns else [c for c in meta.columns if 'breed' in c.lower()][0]
meta_map = dict(zip(meta[iid_col].astype(str), meta[breed_col].astype(str)))
y_breeds = np.array([meta_map[i] for i in iids], dtype=str)
cls_to_idx = {c: i for i, c in enumerate(classes)}
y_idx = np.array([cls_to_idx[b] for b in y_breeds], dtype=int)

# 44-breed equal-weight centroid background on standardized Z
centroids = np.zeros((len(classes), Z.shape[1]), dtype=np.float64)
breed_counts = {}
for ci, b in enumerate(classes):
    mask = (y_idx == ci)
    breed_counts[b] = int(mask.sum())
    centroids[ci] = Z[mask].mean(axis=0)
bg_macro = centroids.mean(axis=0)  # equal weight across 44 breed centroids

# Exact individual true-class signed logit SHAP: phi_{i,j} = w_{y_i, j} * (z_{i,j} - bg_macro_j)
Z_centered = Z - bg_macro[None, :]
W_true = coef[y_idx, :]  # (1289, 50000)
SHAP_true = W_true * Z_centered  # (1289, 50000)

# Cross-check against fig4a_50k_panel_shap.tsv and fig4b_16regions_x_44breeds_shap.tsv
f4a = pd.read_csv(INP / 'fig4a_50k_panel_shap.tsv', sep='\t').set_index('snp_id').loc[snp_order]
# Breed-macro mean |SHAP| per SNP (true-class)
breed_mean_abs = np.zeros((len(classes), Z.shape[1]), dtype=np.float64)
for ci in range(len(classes)):
    breed_mean_abs[ci] = np.abs(SHAP_true[y_idx == ci]).mean(axis=0)
macro_abs_true = breed_mean_abs.mean(axis=0)

# Also check all-class macro mean |SHAP| just to verify which exact definition Fig4A used
# In multinomial linear SHAP: for each class k, mean over individuals of |w_{k,j} * (z_{i,j} - bg_j)|
# Wait: compare directly!
diff_true_macro = np.max(np.abs(macro_abs_true - f4a['global_macro_mean_abs_shap'].to_numpy()))
print(f'Fig4A max_abs_diff (true-class breed-macro): {diff_true_macro:.6e}')
corr_true = np.corrcoef(macro_abs_true, f4a['global_macro_mean_abs_shap'].to_numpy())[0, 1]
print(f'Fig4A Pearson r (true-class breed-macro): {corr_true:.10f}')

# Check Fig4B (16 locked loci x 44 breeds)
mem = pd.read_csv(INP / 'fig4_60_region_member_snps.tsv', sep='\t')
f4b = pd.read_csv(INP / 'fig4b_16regions_x_44breeds_shap.tsv', sep='\t')
print('Fig4_60 columns:', mem.columns.tolist())
print('Fig4B columns:', f4b.columns.tolist())

sid_to_col = {s: i for i, s in enumerate(snp_order)}
loci_col = [c for c in mem.columns if 'display_label' in c or 'locus' in c.lower()][0]
snp_col = 'snp_id'
f4b_loci_col = [c for c in f4b.columns if 'display_label' in c or 'locus' in c.lower()][0]
f4b_breed_col = [c for c in f4b.columns if 'breed' in c.lower()][0]

max_signed_diff = 0.0
max_abs_diff_4b = 0.0
for loc, g in mem.groupby(loci_col):
    cols = [sid_to_col[s] for s in g[snp_col].astype(str)]
    loc_ind_shap = SHAP_true[:, cols].sum(axis=1)  # (1289,)
    sub4b = f4b[f4b[f4b_loci_col] == loc]
    for _, r in sub4b.iterrows():
        b = r[f4b_breed_col]
        ci = cls_to_idx[b]
        vals = loc_ind_shap[y_idx == ci]
        if 'mean_signed_locus_SHAP' in f4b.columns:
            max_signed_diff = max(max_signed_diff, abs(vals.mean() - float(r['mean_signed_locus_SHAP'])))
        if 'mean_abs_locus_SHAP' in f4b.columns:
            max_abs_diff_4b = max(max_abs_diff_4b, abs(np.abs(vals).mean() - float(r['mean_abs_locus_SHAP'])))
print(f'Fig4B max_signed_diff={max_signed_diff:.6e}, max_abs_diff={max_abs_diff_4b:.6e}')

# Build Module 3 outputs (Fig4E)
ks = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 25000, 50000]
locked_60_cols = np.array(sorted({sid_to_col[s] for s in mem[snp_col].astype(str)}), dtype=int)
assert len(locked_60_cols) == 60

# Nearest Hudson FST per breed
fst_mat = pd.read_csv(INP / 'pairwise_hudson_fst_44breeds.tsv', sep='\t', index_col=0)
nearest_fst = {}
nearest_breed = {}
for b in classes:
    s = fst_mat.loc[b].drop(index=b)
    nb = s.idxmin()
    nearest_fst[b] = float(s.min())
    nearest_breed[b] = str(nb)

curve_rows = []
summary_rows = []

for ci, b in enumerate(classes):
    mask = (y_idx == ci)
    # Breed mean signed true-class SHAP per SNP across individuals of breed b
    mean_signed_snp = SHAP_true[mask].mean(axis=0)          # (50000,)
    pos_snp = np.maximum(mean_signed_snp, 0.0)              # positive true-class SHAP per SNP
    total_pos = float(pos_snp.sum())
    order_desc = np.argsort(pos_snp)[::-1]
    pos_sorted = pos_snp[order_desc]
    cum_pos = np.cumsum(pos_sorted)
    cum_frac = cum_pos / total_pos

    for k in ks:
        curve_rows.append({
            'Breed': b,
            'n_samples': breed_counts[b],
            'top_k_snps': k,
            'cum_positive_shap': float(cum_pos[k - 1]),
            'cum_positive_shap_fraction': float(cum_frac[k - 1]),
        })

    n25 = int(np.searchsorted(cum_frac, 0.25) + 1)
    n50 = int(np.searchsorted(cum_frac, 0.50) + 1)
    n80 = int(np.searchsorted(cum_frac, 0.80) + 1)
    top100_frac = float(cum_frac[99])
    top500_frac = float(cum_frac[499])
    locked16_pos = float(pos_snp[locked_60_cols].sum())
    locked16_pos_frac = locked16_pos / total_pos
    # Also individual-level mean of (sum of 16 locked loci positive or signed SHAP / total positive)
    locked16_signed_sum = float(mean_signed_snp[locked_60_cols].sum())
    total_signed_sum = float(mean_signed_snp.sum())
    # Also record top-1 SNP and its contribution
    top1_idx = int(order_desc[0])

    summary_rows.append({
        'Breed': b,
        'n_samples': breed_counts[b],
        'total_positive_shap': total_pos,
        'total_signed_shap': total_signed_sum,
        'N25': n25,
        'N50': n50,
        'N80': n80,
        'top100_positive_shap_fraction': top100_frac,
        'top500_positive_shap_fraction': top500_frac,
        'locked16_positive_shap': locked16_pos,
        'locked16_positive_shap_fraction': locked16_pos_frac,
        'locked16_signed_shap': locked16_signed_sum,
        'top1_snp': snp_order[top1_idx],
        'top1_snp_positive_shap': float(pos_snp[top1_idx]),
        'top1_snp_fraction': float(pos_snp[top1_idx] / total_pos),
        'nearest_Hudson_FST': nearest_fst[b],
        'nearest_FST_breed': nearest_breed[b],
    })

pd.DataFrame(curve_rows).to_csv(OUT / 'Fig4E_44breeds_cumulative_SHAP_curves.tsv', sep='\t', index=False)
sum_df = pd.DataFrame(summary_rows).sort_values('N50')
sum_df.to_csv(OUT / 'Fig4E_44breeds_genetic_architecture_summary.tsv', sep='\t', index=False)

audit = {
    'dosage_note': dosage_note,
    'n_individuals': int(Z.shape[0]),
    'n_snps': int(Z.shape[1]),
    'n_breeds': int(len(classes)),
    'fig4a_max_abs_diff': float(diff_true_macro),
    'fig4a_pearson_r': float(corr_true),
    'fig4b_max_signed_diff': float(max_signed_diff),
    'fig4b_max_abs_diff': float(max_abs_diff_4b),
}
(OUT / 'module3_audit.json').write_text(json.dumps(audit, indent=2))
print('\nTop 8 oligogenic-like breeds (lowest N50):')
print(sum_df.head(8)[['Breed','n_samples','N25','N50','N80','top100_positive_shap_fraction','locked16_positive_shap_fraction','nearest_Hudson_FST']].to_string(index=False))
print('\nTop 8 polygenic-like breeds (highest N50):')
print(sum_df.tail(8)[['Breed','n_samples','N25','N50','N80','top100_positive_shap_fraction','locked16_positive_shap_fraction','nearest_Hudson_FST']].to_string(index=False))


def partial_spearman_rank_residual(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    """Compute partial Spearman correlation via OLS rank residuals followed by scipy.stats.spearmanr."""
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = rankdata(np.asarray(y, dtype=np.float64))
    rc = rankdata(np.asarray(cov, dtype=np.float64))
    A = np.column_stack([np.ones_like(rc), rc])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    rho, pval = spearmanr(ex, ey)
    return float(rho), float(pval)
