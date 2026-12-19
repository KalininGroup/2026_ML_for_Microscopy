"""Build and execute notebooks/03_METRIX_supplementary.ipynb.

nbformat/nbclient are not installed in the local environment (no heavy
installs allowed), so this documented harness executes the real code cells in
order in a fresh namespace (matplotlib Agg), captures real stdout/stderr, and
writes a valid nbformat-4 notebook with the captured outputs embedded.  No
output is fabricated: every stream shown comes from this execution.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    ("markdown", """# METRIX — Supplementary / Post-hoc Analyses (Challenge 3.19, Know When to Stop)

**dFRYX LAB · Microscopy Hackathon 3 · Session 01 notebook 03**

This notebook executes the supplementary, **post-hoc and retrospective** analyses on the frozen METRIX v1 predictions, masks and calibration. It does **not** modify frozen v1 results (`results/v1_outer/**`, `results/v1_inner/**` stay read-only; SHA256 checked before/after), does **not** refit or re-select T=0.70 on outer data, and uses **Standard Starter data only** (3 specimens, 12 ROIs, 48 starter images; the Extended Dataset is not used).

> **Outer-test exposure disclosure.** `scripts/diagnose_views.py` previously printed evaluator-only outer-test predictions and labels for all 12 ROIs. The outer test is therefore not pristine; the design was frozen on training-only inner validation **after** that exposure, the frozen outer evaluation was then run once, and all numbers here are retrospective/post-hoc, not independent confirmation. Effective sample size is about **3 specimens** (12 ROIs).

**What it runs:** (a) robust measurement checks, specimen bias/calibration, interior/boundary decomposition; (b) fraction-specific reliability indicators (exact permutation AUROC, Spearman); (c) per-ROI detector/dwell effects; (d) policy comparison (BSE-only stopping, SE cross-check, high-dwell upgrade, immediate abstention); (e) exact matched-cost and matched-coverage random controls; (f) strict sequential replay + per-step trace; (g) leakage/provenance/inner-outer audit; (h) reliability-signal, leave-one-specimen-out / cluster-jackknife and annotation-boundary sensitivity.

**How to run:** local: `PYTHONPATH=src python scripts/run_notebook_03.py` (rebuilds + executes this notebook). Colab-compatible setup cell below auto-clones the public repository when run in `/content` and uses `data/processed` if present (run `python scripts/download_data.py` once if missing, ~290 MiB HTTP Range)."""),
    ("code", """# --- Colab / local bootstrap (Colab-compatible) ---
import os, sys, subprocess
from pathlib import Path

IN_COLAB = (not Path('src/reliable_sem').exists()) and Path('/content').exists()
if IN_COLAB:
    if not Path('METRIX').exists():
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/dFRYXlab/METRIX.git'], check=True)
    os.chdir('METRIX')
    if not Path('data/processed/index.json').exists():
        print('data/processed missing: run `python scripts/download_data.py` once (HTTP Range ~290 MiB) before executing the analysis cells.')
if str(Path('src').resolve()) not in sys.path:
    sys.path.insert(0, str(Path('src').resolve()))
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
import matplotlib
matplotlib.use('Agg')
import numpy as np
print('repo root:', Path.cwd())
print('numpy:', np.__version__, '| data present:', Path('data/processed/index.json').exists(), '| frozen results present:', Path('results/v1_outer/rows.csv').exists())"""),
    ("code", """# --- Load frozen results, record SHA256 before, re-derive fold evidence with training-only guards ---
import hashlib, json, csv
from pathlib import Path
from reliable_sem import supp_common, supp_measurement, supp_reliability, supp_boundary, supp_policy, supp_audit

def frozen_hashes():
    out = {}
    for d in (Path('results/v1_outer'), Path('results/v1_inner')):
        for p in sorted(d.glob('*')):
            if p.is_file():
                out[str(p)] = supp_common.sha256_file(p)
    return out

BEFORE = frozen_hashes()
bundle = supp_common.build_supp_evidence('data/processed', 'results/v1_outer')
v = bundle['verification']
print('Supplementary version:', supp_common.SUPP_VERSION)
print('Verified against frozen rows:', bundle['verified_against_frozen'])
print('rows compared:', v['rows_compared'], '| mismatches:', len(v['field_mismatches']), '| max abs diff:', max(v['max_abs_diff_by_field'].values()))
print('fold SE offsets match frozen:', v['fold_offsets_match_frozen'], '| base params match:', v['base_parameters_match_frozen'])
print('label accesses during evidence:', v['label_access_during_evidence'], '| during fit (training ROIs only):', {k: d['all_in_training_rois'] for k, d in v['label_access_during_fit'].items()})
print('folds:', [(f['outer_fold_held_out'], round(100*f['se_offset'], 4)) for f in bundle['folds_meta']], 'SE offset in pp')
assert bundle['verified_against_frozen']"""),
    ("markdown", """## 1. (a) Measurement checks, specimen bias & calibration, interior/boundary decomposition

Label-aware diagnostic evaluation only (never used by any decision rule). Units: fractions in [0,1], errors in pp, IoU unitless."""),
    ("code", """# --- (a) measurement / calibration / boundary decomposition ---
meas = supp_measurement.run_measurement_analysis(bundle, output_dir=None)
print('--- Per-specimen mean signed error (pp) and MAE (pp) for key views (n=4 ROIs/specimen) ---')
print(f"{'specimen':12s} {'view':14s} {'signed_pp':>10s} {'mae_pp':>8s} {'iou':>6s} {'over5':>5s}")
for r in meas['specimen_bias_rows']:
    if r['view_label'] in ('bse_low', 'se_low_raw', 'se_low_cal', 'bse_high', 'fused_low_se', 'fused_high_se'):
        print(f"{r['specimen']:12s} {r['view_label']:14s} {r['mean_signed_error_pp']:10.2f} {r['mae_pp']:8.2f} {r['mean_iou']:6.3f} {r['n_over_5pp']:5d}")

cd = meas['calibration_diagnostics']
print('\\n--- SE additive-offset calibration diagnostics (training-only cross-fitted residuals, 8 per fold) ---')
for f in cd['per_fold_offset_estimation']:
    print(f"{f['outer_fold_held_out']:12s} offset={f['offset_pp_recomputed']:7.3f} pp (frozen {f['offset_pp_frozen']:7.3f}) | residual sd={f['residual_sd_pp']:.2f} pp | SE(mean)={f['offset_se_pp']:.2f} pp | train-specimen residual means={ {k: round(v,2) for k,v in f['residuals_by_training_specimen_mean_pp'].items()} }")
print('pooled signed SE bias raw=%.3f pp -> calibrated=%.3f pp (zero by fold-mean construction; NOT unbiasedness)' % (cd['pooled_mean_signed_se_low_raw_pp'], cd['pooled_mean_signed_se_low_calibrated_pp']))
print('per-specimen mean signed calibrated-SE bias (pp):', {k: round(v['se_low_cal'], 2) for k, v in cd['per_specimen_mean_signed_error_pp'].items()})
print('per-specimen mean signed raw-SE bias (pp):     ', {k: round(v['se_low_raw'], 2) for k, v in cd['per_specimen_mean_signed_error_pp'].items()})
print('per-specimen mean signed BSE-low bias (pp):    ', {k: round(v['bse_low'], 2) for k, v in cd['per_specimen_mean_signed_error_pp'].items()})

print('\\n--- Phase interior / boundary-band / exterior decomposition (reference masks, +/-2 px 8-connected band) ---')
print(f"{'view':9s} {'MAE_pp':>7s} {'band%':>6s} {'intFN%':>7s} {'extFP%':>7s} {'band_of_img%':>12s} {'signed_band':>11s} {'signed_int':>10s} {'signed_ext':>10s}")
for r in meas['boundary_decomposition_summary']:
    print(f"{r['view']:9s} {r['mean_abs_error_pp']:7.2f} {100*r['macro_share_boundary_band_of_error']:6.1f} {100*r['macro_share_interior_fn_of_error']:7.1f} {100*r['macro_share_exterior_fp_of_error']:7.1f} {100*r['mean_boundary_band_share_of_image']:12.1f} {r['mean_signed_contribution_boundary_band_pp']:11.2f} {r['mean_signed_contribution_interior_fn_pp']:10.2f} {r['mean_signed_contribution_exterior_fp_pp']:10.2f}")

print('\\n--- Otsu-threshold sensitivity (label-free robustness proxy: fraction change for threshold +/-0.02) ---')
for r in meas['threshold_sensitivity_summary']:
    print(f"{r['view']:9s} mean spread={r['mean_fraction_spread_pp']:.2f} pp | max spread={r['max_fraction_spread_pp']:.2f} pp")
assert abs(cd['pooled_mean_signed_se_low_calibrated_pp']) < 1e-9"""),
    ("markdown", """## 2. (b) Fraction-specific reliability indicators + (h) LOSO / cluster jackknife

Exact permutation AUROC over all C(n, n_pos) label assignments (n=12, 8 positive / 4 negative for the fused predictors -> 495 permutations). **These nominal ROI-level p-values are exploratory/unclustered only**: they assume the 12 ROIs are exchangeable, ignore clustering within 3 specimens, and cannot support specimen-generalizable significance claims. Specimen-cluster-aware descriptive review (`h_cluster_aware_reliability.json`; effective n=3 specimens): per-specimen AUROC, exact within-specimen stratified label permutation (36 assignments, descriptive only), leave-one-specimen-out AUROC, specimen-cluster jackknife SE/descriptive interval, and fragility checks. Spearman p-values: asymptotic plus 20,000-draw Monte-Carlo permutation (seed 20261217); also nominal/unclustered. Scores marked "NOT online" use future/all views and are diagnostic only."""),
    ("code", """# --- (b) reliability associations & fraction-level bins ---
rel = supp_reliability.run_reliability_analysis(bundle, output_dir=None, n_mc=20000)
print('--- Selected reliability associations for abs error > 5 pp (n=12; 8 positive / 4 negative unless noted) ---')
show = [
    ('fused_low_se', 'D_low'), ('fused_low_se', 'abs_se_cal_minus_low_pp'), ('fused_low_se', 'fused_low_predicted_fraction'),
    ('fused_low_se', 'raw_view_range_pp'), ('fused_low_se', 'threshold_spread_bse_low_pp'), ('fused_low_se', 'reference_fraction'),
    ('fused_high_se', 'D_high'), ('adaptive_final', 'D_low'), ('bse_low', 'threshold_spread_bse_low_pp'), ('bse_high', 'bse_high_predicted_fraction'),
]
print(f"{'family':13s} {'score':30s} {'n/pos':>6s} {'AUROC':>6s} {'p_gt':>6s} {'p_2s':>6s} {'rho':>6s} {'p_mc':>6s} {'exclOut':>7s} {'noNital':>7s} {'LOSO':>11s}")
for a in rel['associations']:
    if (a['prediction_family'], a['score']) in show:
        def f3(x): return '  n/a' if x is None else f'{x:.3f}'
        print(f"{a['prediction_family']:13s} {a['score']:30s} {str(a['n'])+'/'+str(a['n_positive']):>6s} {f3(a['auroc'])} {f3(a['exact_perm_p_greater'])} {f3(a['exact_perm_p_two_sided'])} {f3(a['spearman_rho_score_vs_abs_error'])} {f3(a['spearman_p_perm_mc'])} {f3(a['auroc_excl_nital_outlier'])} {f3(a['auroc_excl_all_nital_rois'])} [{f3(a['auroc_loso_min'])},{f3(a['auroc_loso_max'])}]")

print('\\n--- Fraction-level bins for fused_low_se (binned by PREDICTED fraction; error does not increase with fraction level) ---')
for r in rel['fraction_bins']:
    if r['prediction_family'] == 'fused_low_se' and r['binning_variable'] == 'predicted_fraction':
        print(f"{r['fraction_bin']:13s} n={r['n_rois']} mean|err|={r['mean_abs_error_pp']:6.2f} pp signed={r['mean_signed_error_pp']:6.2f} pp mean D_low={r['mean_D_low']:.3f} over5={r['n_over_5pp']}")

print('\\n--- (h) Leave-one-specimen-out / cluster jackknife (descriptive only; effective n=3 specimens) ---')
for r in rel['loso_jackknife']:
    if r['policy'] == 'METRIX_adaptive' and r['metric'] in ('coverage', 'all_region_mae_pp', 'accepted_mae_pp', 'accepted_iou', 'wrong_stop_fraction_of_all', 'wrong_stop_fraction_of_accepted'):
        fmt = lambda x: 'None' if x is None else f'{x:.3f}'
        print(f"{r['metric']:30s} all3={fmt(r['macro_value_all3'])} specimen[{r['specimen_min']:.3f},{r['specimen_max']:.3f}] LOSO[{r['loso_min']:.3f},{r['loso_max']:.3f}] jackSE={r['jackknife_se']:.3f} descriptive95=[{r['descriptive_interval_low']:.3f},{r['descriptive_interval_high']:.3f}]")

print('\\n--- Specimen-cluster-aware descriptive review of D_low (effective n=3 specimens; nominal p-values exploratory/unclustered) ---')
ca = rel['cluster_aware_reliability']
print('per-specimen:', {s: {'n_pos': v['n_positive'], 'n_neg': v['n_negative'], 'auroc': None if v['auroc'] is None else round(v['auroc'], 4)} for s, v in ca['per_specimen'].items()})
st = ca['within_specimen_two_sided_permutation']
print(f"within-specimen stratified permutation: {st['n_permutations']} assignments; pooled AUROC {st['auroc_pooled']:.4f}, one-sided p={st['stratified_perm_p_greater_pooled']:.4f}, two-sided p={st['stratified_perm_p_two_sided_pooled']:.4f}; specimen-macro AUROC {st['auroc_specimen_macro']:.4f} (descriptive only)")
print(f"LOSO AUROC range [{ca['loso_min']:.4f}, {ca['loso_max']:.4f}]; cluster-jackknife SE {ca['cluster_jackknife_se']:.4f}; descriptive interval [{ca['descriptive_interval_low']:.4f}, {ca['descriptive_interval_high']:.4f}] (not a formal CI)")
print('nominal unclustered ROI-level test (EXPLORATORY ONLY):', {k: round(v, 4) if isinstance(v, float) else v for k, v in ca['nominal_unclustered_roi_level_test'].items() if k != 'interpretation'})
print('fragility:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ca['fragility'].items()})"""),
    ("code", """# --- (h) annotation-boundary sensitivity (+/-1, +/-2 px reference erosion/dilation; assumption-based, not corrected truth) ---
bnd = supp_boundary.run_annotation_boundary_sensitivity(bundle, output_dir=None)
print(f"{'policy':18s} {'perturbation':12s} {'ref_frac':>8s} {'allMAE':>7s} {'accMAE':>7s} {'wrongAll':>8s} {'wrongAcc':>8s} {'nWrong':>6s} {'accIoU':>6s} {'cross':>5s}")
for r in bnd['summary_rows']:
    if r['policy'] in ('METRIX_adaptive', 'METRIX_pair', 'METRIX_fixed_low', 'METRIX_fixed_high', 'METRIX_se_calibrated'):
        print(f"{r['policy']:18s} {r['perturbation']:12s} {r['mean_reference_fraction']:8.4f} {r['all_region_mae_pp']:7.2f} {r['accepted_mae_pp']:7.2f} {r['wrong_stop_fraction_of_all']:8.3f} {r['wrong_stop_fraction_of_accepted']:8.3f} {r['n_wrong_stop_accepted']:6d} {r['accepted_iou']:6.3f} {r['n_tolerance_crossings_vs_original']:5d}")
print('\\nCoverage is identical across perturbations (decisions are label-free). Tolerance crossings vs original:', sum(1 for r in bnd['tolerance_crossings'] if r['policy'] != 'training_mean'), 'across 6 non-training policies; adaptive has', sum(1 for r in bnd['tolerance_crossings'] if r['policy'] == 'METRIX_adaptive'), 'crossings.')"""),
    ("markdown", """## 3. (c) Per-ROI detector / dwell effects and (d) policy comparison

All policies reuse frozen fold models/predictions/calibration; no refit; T=0.70 fixed. `bse_only_gate_*` uses D_bse = 1 - IoU(bse_low, bse_high) with no SE; `pair_gate_immediate_abstain_no_upgrade` (post-hoc comparator, **scoped to T=0.70 only**) abstains on D_low > 0.70 without buying high-dwell BSE: it reduces the cumulative cost proxy from 20,552,089.6 to 10,066,329.6 (51.02% reduction under replay; the cost identity of one bse_high view on the single escalated ROI) with unchanged accepted MAE 8.2005 pp (macro; pooled 8.6579), coverage 11/12, accepted IoU 0.5209 and wrong-stop 0.5833/0.6111 macro (pooled 7/11=0.6364); all-region MAE 11.3020 vs 11.3152 pp. Limitations: wrong-stop remains high (7 accepted errors >5 pp among 11 accepted; macro definitions per specimen), coverage is 11/12 not all, cost proxy is not real acquisition time or electron dose, retrospective/post-hoc on an already-exposed outer test with effective n≈3 specimens, at T=0.70 upgrade changed no accept/abstain decision and flipped 0/12 tolerance statuses, **but decisions differ at T=0.50/0.60/0.65** (T-grid printed below; not evidence high-dwell is never useful); not a free or unconditional improvement. Pair fusion is the most consistent positive result but improves only 2 of 3 held-out specimens (worse than BSE-low and BSE-high on Q980_9h_AC). Macro metrics are primary; pooled/micro footnoted above."""),
    ("code", """# --- (c) view effects ---
ve = supp_policy.run_view_effect_analysis(bundle, output_dir=None)
print('--- Per-ROI view-level absolute errors (pp) and paired effects (negative = second-named option lower error) ---')
print(f"{'roi':28s} {'bseLow':>6s} {'seRaw':>6s} {'seCal':>6s} {'bseHi':>6s} {'seHiCal':>7s} {'hiVSlow':>7s} {'seXchk':>7s} {'upgrade':>7s}")
for r in ve['rows']:
    print(f"{r['roi']:28s} {r['bse_low_abs_error_pp']:6.1f} {r['se_low_raw_abs_error_pp']:6.1f} {r['se_low_cal_abs_error_pp']:6.1f} {r['bse_high_abs_error_pp']:6.1f} {r['se_high_cal_abs_error_pp']:7.1f} {r['bse_high_minus_bse_low_abs_error_pp']:+7.1f} {r['se_low_cal_minus_bse_low_abs_error_pp']:+7.1f} {r['upgrade_stage2_minus_stage1_abs_error_pp']:+7.1f}")
print('\\n--- Summary ---')
for s in ve['summary']:
    print(f"{s['group']:12s} n={s['n_rois']:2d} | high-dwell BSE helps {s['n_bse_high_dwell_helps']:2d}/{s['n_rois']} (mean diff {s['mean_bse_high_minus_low_abs_error_pp']:+.2f} pp) | high-dwell SE helps {s['n_se_high_dwell_helps']:2d}/{s['n_rois']} (mean {s['mean_se_high_minus_se_low_cal_abs_error_pp']:+.2f} pp) | SE cross-check helps {s['n_se_crosscheck_helps_vs_bse_low']:2d}/{s['n_rois']} (mean {s['mean_se_cal_minus_bse_low_abs_error_pp']:+.2f} pp) | stage-2 upgrade helps {s['n_upgrade_helps_vs_stage1']:2d}, hurts {s['n_upgrade_hurts_vs_stage1']:2d} (mean {s['mean_upgrade_stage2_minus_stage1_abs_error_pp']:+.2f} pp), flips 5pp status {s['n_upgrade_wrong_side_5pp']}")"""),
    ("code", """# --- (d) policy comparison ---
pol = supp_policy.run_policy_comparison(bundle, output_dir=None)
assert pol['verification_vs_frozen']['all_frozen_equivalents_match'], 'frozen-equivalent policies must match frozen rows'
print('Frozen-equivalent policies reproduce frozen rows exactly: max |prediction diff| =', pol['verification_vs_frozen']['max_abs_prediction_diff'])
print(f"{'policy':42s} {'cov':>5s} {'allMAE':>7s} {'accMAE':>7s} {'allIoU':>6s} {'accIoU':>6s} {'wAll':>5s} {'wAcc':>5s} {'cost':>12s} {'%AH':>6s}")
for r in pol['macro_rows']:
    def fm(x, d=2): return ' n/a' if x is None else f'{x:.{d}f}'
    print(f"{r['policy']:42s} {r['coverage']:5.2f} {r['all_region_mae_pp']:7.2f} {r['accepted_mae_pp']:7.2f} {fm(r['all_region_iou'],3):>6s} {fm(r['accepted_iou'],3):>6s} {r['wrong_stop_fraction_of_all']:5.2f} {r['wrong_stop_fraction_of_accepted']:5.2f} {r['total_cost_proxy']:12.1f} {r['cost_pct_of_always_high']:6.1f}")
print('\\nAll-region MAE of frozen adaptive =', round(pol['adaptive_frozen_all_region_mae_pp'], 4), 'pp vs always-accept pair =', round(pol['macro_rows'][5]['all_region_mae_pp'], 4), 'pp')
print('BSE-only gate accepted ROIs:', next(r['n_accepted'] for r in pol['macro_rows'] if r['policy'] == 'bse_only_gate_abstain_high'), '/ 12 (gate blind: D_bse <= 0.70 everywhere)')
print('\\n--- Supplementary T-grid 0.50-0.95: frozen adaptive upgrade vs post-hoc immediate abstention (scope: T=0.70 only for zero decision changes) ---')
tg = supp_policy.run_immediate_abstain_threshold_grid(bundle, output_dir=None)
print(f"{'T':>4s} {'aCov':>5s} {'aAll':>6s} {'aAcc':>6s} {'aEsc':>4s} {'aCost':>12s} {'iCov':>5s} {'iAll':>6s} {'iAcc':>6s} {'iCost':>11s} {'chg':>3s} {'save%':>6s}")
for r in tg['threshold_grid']:
    fa = '  n/a' if r['adaptive_accepted_mae_pp'] is None else f"{r['adaptive_accepted_mae_pp']:6.2f}"
    fi = '  n/a' if r['immediate_accepted_mae_pp'] is None else f"{r['immediate_accepted_mae_pp']:6.2f}"
    print(f"{r['decision_threshold']:4.2f} {r['adaptive_coverage']:5.2f} {r['adaptive_all_region_mae_pp']:6.2f} {fa:>6s} {r['adaptive_n_escalated']:4d} {r['adaptive_total_cost_proxy']:12.1f} {r['immediate_coverage']:5.2f} {r['immediate_all_region_mae_pp']:6.2f} {fi:>6s} {r['immediate_total_cost_proxy']:11.1f} {r['n_accept_abstain_decisions_changed']:3d} {r['cost_proxy_reduction_vs_adaptive_pct_at_same_T']:6.2f}")
print('T=0.70-0.90 identical decisions because no ROI has D_low between 0.684 and 0.925 (data sparsity, not robustness); decisions differ at T=0.50/0.60/0.65.')"""),
    ("markdown", """## 4. (e) Exact matched-cost and matched-coverage random controls

No seeds or cherry-picking: exhaustive enumeration. All high-dwell views cost 10,485,760 proxy units and all base pairs together cost 10,066,329.6 (different low dwells change per-ROI but not total cost), so exact matching is possible in closed form. **The 144 controls are a 12×12 escalation×abstention grid, not independent draws; "grid_position"/"percentile" below are descriptive positions, NOT p-values or significance tests.** 7/144 lower accepted MAE mainly reflects that the gate abstained on the single worst ROI (1/12 possible abstentions); adaptive all-region MAE is worse than 96/144 grid points. Frozen seeds 0–19 sample only 4 distinct subsets in the AsCast fold, so seed SD overstates information; exact 12-ROI single-escalation enumeration is reported."""),
    ("code", """# --- (e) exact matched-cost / matched-coverage controls ---
ctrl = supp_policy.run_matched_controls(bundle, output_dir=None)
for key in ('single_escalation_matched_cost', 'matched_cost_and_coverage_144', 'matched_coverage_only_pair_cost_12'):
    s = ctrl[key]
    print(f"\\n=== {key} | n={s['n_controls']} | cost each={s['cost_proxy_each']:.1f} | coverage each={s.get('coverage_each', 'matches adaptive' if key=='single_escalation_matched_cost' else '')} ===")
    for metric in ('accepted_mae_pp', 'all_region_mae_pp', 'accepted_iou', 'wrong_stop_fraction_of_all', 'wrong_stop_fraction_of_accepted'):
        d = s['distribution'][metric]
        c = s['adaptive_comparison'][metric]
        print(f"{metric:30s} controls mean={d['mean']:.3f} sd={d['sd']:.3f} range=[{d['min']:.3f},{d['max']:.3f}] | adaptive={c['adaptive_value']:.3f} | lower/better={c['n_controls_better_than_adaptive']} equal={c['n_controls_equal_to_adaptive']} worse={c['n_controls_worse_than_adaptive']} grid_position={c['empirical_percentile_of_adaptive']:.3f} (descriptive, NOT significance)")
print('\\nSingle-escalation controls (all 12, cost = 20,552,089.6, coverage 1.00):')
for r in supp_common.read_csv('results/supplementary/e_matched_cost_single_escalation.csv'):
    print(f"  escalate {r['escalated_roi']:28s} acceptedMAE={float(r['accepted_mae_pp']):6.3f} pp wrong_all={float(r['wrong_stop_fraction_of_all']):.3f} wrong_acc={float(r['wrong_stop_fraction_of_accepted']):.3f} accIoU={float(r['accepted_iou']):.3f}")
ref = ctrl['frozen_seeded_equal_cost_reference_seeds_0_19']
print('\\nFrozen 20-seed equal-cost random (coverage 1.00, NOT matched coverage): mae_pp mean=%.4f sd=%.4f range=[%.4f, %.4f]' % (ref['mae_pp']['mean'], ref['mae_pp']['sd'], ref['mae_pp']['min'], ref['mae_pp']['max']))"""),
    ("markdown", """## 5. (f) Strict sequential replay audit and (g) leakage / provenance / inner-outer audit

The replay uses the starter's `Replay` API step-by-step with a poisoned label loader (raises on any label access). The trace is validated for allowed view sequences, no future views in `available_evidence`, cost consistency and terminal decisions equal to frozen `rows.csv`."""),
    ("code", """# --- (f) strict sequential replay ---
replay = supp_audit.run_replay_audit(bundle, output_dir=None)
print('Replay audit all checks passed:', replay['all_checks_passed'])
print('trace rows:', replay['n_trace_rows'], '| ROIs:', replay['n_rois'], '| escalated ROIs:', replay['escalated_rois'])
print('violations:', replay['leakage_guard_violations'], '| deterministic rerun identical:', replay['deterministic_rerun_identical'])
print('label access attempts under poison loader:', replay['poisoned_label_access_attempts'], '| held-out guard test tripped:', replay['heldout_guard_test_tripped'])
print('mismatches vs frozen adaptive rows:', replay['mismatches_vs_frozen_adaptive_rows'])
print('\\n--- Per-step decision trace (first rows; columns subset) ---')
print(f"{'roi':24s} {'step':>4s} {'acquired':>9s} {'cum_cost':>11s} {'frac_hat':>8s} {'decision':>8s} {'reason_code':28s}")
for r in replay['trace_rows'][:10]:
    fh = '' if isinstance(r['fraction_hat'], float) and np.isnan(r['fraction_hat']) else f"{r['fraction_hat']:.4f}"
    print(f"{r['roi_id']:24s} {int(r['step']):4d} {r['acquired_view']:>9s} {r['cumulative_cost']:11.1f} {fh:>8s} {r['decision']:>8s} {r['reason_code']:28s}")
assert replay['all_checks_passed']"""),
    ("code", """# --- (g) provenance / leakage / inner-outer evaluation audit ---
prov = supp_audit.run_provenance_audit(bundle, output_dir=None)
print('Provenance audit all checks passed:', prov['all_checks_passed'], '| checks:', len(prov['checks']), '| failed:', [c['check'] for c in prov['checks'] if not c['passed']])
print('all views dark polarity in outer folds:', prov['all_views_polarity_dark_in_outer_folds'])
print('all-region MAE (pp) recomputed from frozen rows: adaptive=%.4f pair=%.4f' % (prov['adaptive_all_region_mae_pp'], prov['pair_all_region_mae_pp']))
ig = prov['inner_artifact_audit']['inner_mask_gate_recomputed']
print('Inner mask-gate re-derived from results/v1_inner/mask_gate_instances.json: n=%d AUROC(D_low)=%.4f' % (ig['n_instances'], ig['auroc_dis_low_for_fused_low_error_gt_5pp']))
print('Inner T=0.70 gate:', {k: round(v, 4) if isinstance(v, float) else v for k, v in ig['t070'].items()})
print('\\n--- Provenance table (item | chosen_on | verified_from_artifacts) ---')
for row in prov['provenance_table']:
    print(f"- {row['item']} | {row['chosen_on']} | {row['verified_from_artifacts']}")"""),
    ("markdown", """## 6. Integrity check and reproducibility summary"""),
    ("code", """# --- frozen SHA256 before/after and headline summary ---
AFTER = frozen_hashes()
print('Frozen files hashed:', len(BEFORE), '| byte-identical before/after:', BEFORE == AFTER)
assert BEFORE == AFTER
adaptive = next(r for r in pol['macro_rows'] if r['policy'] == 'adaptive_upgrade_T070')
pair = next(r for r in pol['macro_rows'] if r['policy'] == 'pair_fused_accept_all')
imm = next(r for r in pol['macro_rows'] if r['policy'] == 'pair_gate_immediate_abstain_no_upgrade')
print('\\nHEADLINE (supplementary, post-hoc, retrospective; outer test previously exposed; n=12 ROIs / 3 specimens):')
print(f"  METRIX_adaptive frozen primary: coverage={adaptive['coverage']:.4f}, accepted MAE={adaptive['accepted_mae_pp']:.4f} pp, all-region MAE={adaptive['all_region_mae_pp']:.4f} pp, IoU(accepted)={adaptive['accepted_iou']:.4f}, wrong-stop/all={adaptive['wrong_stop_fraction_of_all']:.4f}, wrong-stop/accepted={adaptive['wrong_stop_fraction_of_accepted']:.4f}, cost={adaptive['total_cost_proxy']:.1f} ({adaptive['cost_pct_of_always_high']:.1f}% of always-high)")
print(f"  METRIX_pair (always accept): accepted=all-region MAE={pair['all_region_mae_pp']:.4f} pp, cost={pair['total_cost_proxy']:.1f}")
print(f"  Immediate abstention without high-dwell upgrade (post-hoc): accepted MAE={imm['accepted_mae_pp']:.4f} pp, coverage={imm['coverage']:.4f}, wrong-stop/all={imm['wrong_stop_fraction_of_all']:.4f}, wrong-stop/accepted={imm['wrong_stop_fraction_of_accepted']:.4f}, cost={imm['total_cost_proxy']:.1f}")
print('  Abstention avoids ACCEPTING the 40.55 pp error on AsCast_Detail_Nital; it does not remove that reported estimate/error. Effective n ~ 3 specimens.')
print('\\nFull supplementary outputs: results/supplementary/ (run `python scripts/supp_run_all.py`); figure source package: deliverables/METRIX-Figure-Source-Package.zip')"""),
]


def build_notebook_dict(outputs_by_cell=None):
    cells = []
    idx = 0
    for cell_type, src in CELLS:
        cell = {
            "cell_type": cell_type,
            "metadata": {},
            "source": [line + "\n" for line in src.split("\n")[:-1]] + [src.split("\n")[-1]],
        }
        if cell_type == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            if outputs_by_cell and idx in outputs_by_cell:
                cell["execution_count"] = outputs_by_cell[idx]["execution_count"]
                cell["outputs"] = outputs_by_cell[idx]["outputs"]
        cells.append(cell)
        idx += 1
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": sys.version.split()[0]},
            "title": "METRIX supplementary analyses (Session 01, Challenge 3.19)",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def execute_notebook(nb_path: Path, workdir: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    outputs_by_cell = {}
    count = 0
    import os
    old_cwd = Path.cwd()
    os.chdir(workdir)
    try:
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            source = "".join(cell["source"])
            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            error = None
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                try:
                    code_obj = compile(source, f"<cell {idx}>", "exec")
                    exec(code_obj, namespace)
                except Exception:
                    error = traceback.format_exc()
            outputs = []
            out_text = stdout_buf.getvalue()
            if out_text:
                outputs.append({"output_type": "stream", "name": "stdout", "text": out_text.splitlines(keepends=True)})
            err_text = stderr_buf.getvalue()
            if err_text:
                outputs.append({"output_type": "stream", "name": "stderr", "text": err_text.splitlines(keepends=True)})
            if error:
                outputs.append({"output_type": "error", "ename": "ExecutionError", "evalue": error.splitlines()[-1], "traceback": error.splitlines()})
            outputs_by_cell[idx] = {"execution_count": count, "outputs": outputs}
            cell["execution_count"] = count
            cell["outputs"] = outputs
            if error:
                nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                raise RuntimeError(f"Notebook cell {idx} failed:\n{error}")
    finally:
        os.chdir(old_cwd)
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="notebooks/03_METRIX_supplementary.ipynb")
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args()
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook_dict()
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.no_execute:
        print("wrote", out_path)
        return
    n = execute_notebook(out_path, ROOT)
    nb_after = json.loads(out_path.read_text(encoding="utf-8"))
    n_err = sum(1 for c in nb_after["cells"] for o in c.get("outputs", []) if o.get("output_type") == "error")
    total_out = sum(len(c.get("outputs", [])) for c in nb_after["cells"])
    print(f"Executed notebook {out_path}: {n} code cells, {total_out} output blocks, errors={n_err}")
    if n_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
