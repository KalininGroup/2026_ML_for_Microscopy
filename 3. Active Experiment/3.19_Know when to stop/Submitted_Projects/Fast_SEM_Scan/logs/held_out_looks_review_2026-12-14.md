# Held-out looks made during the plan review (Mon 14 Dec 2026)

Record of every statistic the reviewing session computed from held-out results, so the README can disclose them exactly. Written 19:43 EST, 14 Dec 2026.

## When

One command, run once. Sent 2026-12-14 19:34:02 EST (2026-12-15 00:34:02 UTC); output returned 19:34:10 EST. Times are from the reviewing session's own transcript. Both correlations came from this single run.

## Input

- File: `results/e10/roi_results.csv`, written 19:31:32 EST, 145 lines (header + 144 rows), sha256 `28861b0ac76056b82146759a54440dc80c65a9b4122f6b26e0d83583a5634615`.
- Rows: all 144 (3 seeds x 12 regions x 4 views; every `policy` starts with `unet`). Outer models only, seeds 0, 1, 2, forced answer, single view per row, standard 1024 crop.
- Columns used: `seed`, `roi`, `view`, `predicted_fraction`, `error_pp`, `signed_error_pp`.
- No probability map, mask, image or inner-model file was read by this command.

## Command (verbatim, run from the entry folder with `.venv/Scripts/python.exe -`)

```python
import pandas as pd, numpy as np
d=pd.read_csv('results/e10/roi_results.csv')
print(d.columns.tolist()); print(d.policy.unique())
u=d[d.policy.str.startswith('unet')]
for v in ['bse_low','se_low','bse_high','se_high']:
    s=u[u.view==v]
    p=s.pivot(index='roi',columns='seed',values='signed_error_pp')
    print('\n',v); print(p.round(1).to_string())
    a=p.abs()
    print('over5 per seed',(a>5).sum().to_dict(),'over2',(a>2).sum().to_dict(),'plain MAE',a.mean().round(2).to_dict())
    print('mean-of-seeds signed -> abs MAE',p.mean(axis=1).abs().mean().round(2), 'seed range per roi mean',(p.max(axis=1)-p.min(axis=1)).mean().round(2))
# does seed spread (label-free) track error at bse_low?
s=u[u.view=='bse_low']; p=s.pivot(index='roi',columns='seed',values='predicted_fraction')*100
e=s.pivot(index='roi',columns='seed',values='error_pp')
from scipy.stats import spearmanr
print('\nspearman(seed range of prediction, mean abs err) bse_low:',spearmanr(p.max(axis=1)-p.min(axis=1), e.mean(axis=1)))
# BSE vs SE low disagreement vs bse_low error per seed
for sd in [0,1,2]:
    b=u[(u.view=='bse_low')&(u.seed==sd)].set_index('roi'); se=u[(u.view=='se_low')&(u.seed==sd)].set_index('roi')
    dis=(b.predicted_fraction-se.predicted_fraction).abs()*100
    print('seed',sd,'spearman(|fBSE-fSE|, bse_low err)',round(spearmanr(dis,b.error_pp)[0],2),' vs max(bse,se err)',round(spearmanr(dis,np.maximum(b.error_pp,se.error_pp))[0],2))
```

## Definitions

**Correlation 1, seed spread against error.**
- x, per region (n = 12): max minus min over seeds 0, 1, 2 of the `bse_low` predicted fraction, in pp. Label-free.
- y, per region: mean over seeds 0, 1, 2 of `error_pp` at `bse_low`.
- Statistic: Spearman rank correlation (`scipy.stats.spearmanr`), one value over the 12 regions, all three folds pooled.

**Correlation 2, detector disagreement against error.**
- x, per region, per seed (n = 12 each): `|predicted_fraction(bse_low) - predicted_fraction(se_low)| x 100`, the difference of the two single-view fractions from the same seed's outer model.
- This is **not** the preregistered feature in full: no shift alignment was applied, no fused map was made, and the "share of pixels where the two masks differ" version was not computed.
- y (a): `error_pp` at `bse_low`, same seed. y (b): the larger of the `bse_low` and `se_low` `error_pp`, same seed.
- Statistic: Spearman rank correlation, one value per seed over the 12 regions, folds pooled. No p-values were computed for these.

Neither correlation used a fitted model, a threshold, or any inner (cross-fitted) prediction.

## Every number printed

```
['seed', 'fold', 'specimen', 'roi', 'view', 'policy', 'threshold', 'predicted_fraction', 'reference_fraction', 'error_pp', 'signed_error_pp', 'iou', 'cost_single_view', 'cost_with_bse_low', 'replay_requests']
['unet_bse_low', 'unet_bse_high', 'unet_se_low', 'unet_se_high']

 bse_low  (signed error, pp)
seed                           0    1    2
AsCast_Detail_Nital          4.3  6.0  8.6
AsCast_Detail_Vilella       -4.6 -4.7 -2.9
AsCast_Overview_Nital       -1.7  2.4  5.2
AsCast_Overview_Vilella      2.7  2.5  2.8
Q980_0h_WC_Detail_Nital      0.9  1.5  0.7
Q980_0h_WC_Detail_Vilella    0.2  0.4  0.3
Q980_0h_WC_Overview_Nital    1.8  1.7  2.4
Q980_0h_WC_Overview_Vilella  1.4  1.6  1.6
Q980_9h_AC_Detail_Nital     -3.1 -8.8 -9.5
Q980_9h_AC_Detail_Vilella    0.4  0.4  0.4
Q980_9h_AC_Overview_Nital   -4.6 -4.7 -4.8
Q980_9h_AC_Overview_Vilella -3.6 -4.3 -4.1
over5 per seed {0: 0, 1: 2, 2: 3} over2 {0: 6, 1: 7, 2: 8} plain MAE {0: 2.43, 1: 3.24, 2: 3.6}
mean-of-seeds signed -> abs MAE 3.0 seed range per roi mean 1.89

 se_low
seed                            0     1     2
AsCast_Detail_Nital           2.0   6.2   5.1
AsCast_Detail_Vilella         5.2   5.7   6.3
AsCast_Overview_Nital        18.6  33.5  34.1
AsCast_Overview_Vilella       2.6  14.4  10.8
Q980_0h_WC_Detail_Nital       1.2   1.8   2.0
Q980_0h_WC_Detail_Vilella     0.2   0.5   0.2
Q980_0h_WC_Overview_Nital     0.1   0.2   0.4
Q980_0h_WC_Overview_Vilella   1.2   0.4   1.4
Q980_9h_AC_Detail_Nital      -0.5  -1.6 -13.3
Q980_9h_AC_Detail_Vilella     0.1   0.1   0.1
Q980_9h_AC_Overview_Nital     4.6   7.2   1.8
Q980_9h_AC_Overview_Vilella  -2.7  -2.8  -2.4
over5 per seed {0: 2, 1: 5, 2: 5} over2 {0: 5, 1: 6, 2: 6} plain MAE {0: 3.25, 1: 6.19, 2: 6.49}
mean-of-seeds signed -> abs MAE 5.31 seed range per roi mean 4.47

 bse_high
seed                           0    1    2
AsCast_Detail_Nital         -0.6 -2.8 -0.2
AsCast_Detail_Vilella        0.3  0.5  2.8
AsCast_Overview_Nital       -1.5 -2.5 -1.3
AsCast_Overview_Vilella      0.9  0.3  1.3
Q980_0h_WC_Detail_Nital      1.0  1.0  0.9
Q980_0h_WC_Detail_Vilella   -0.0 -0.0  0.1
Q980_0h_WC_Overview_Nital    1.8  1.7  1.9
Q980_0h_WC_Overview_Vilella  0.9  1.1  1.1
Q980_9h_AC_Detail_Nital      0.3  0.2  0.3
Q980_9h_AC_Detail_Vilella    0.3  0.2  0.3
Q980_9h_AC_Overview_Nital   -2.9 -3.5 -3.3
Q980_9h_AC_Overview_Vilella -1.2 -1.6 -1.5
over5 per seed {0: 0, 1: 0, 2: 0} over2 {0: 1, 1: 3, 2: 2} plain MAE {0: 0.98, 1: 1.29, 2: 1.26}
mean-of-seeds signed -> abs MAE 1.17 seed range per roi mean 0.76

 se_high
seed                           0    1    2
AsCast_Detail_Nital          2.1  3.4  2.1
AsCast_Detail_Vilella        7.7  7.2  7.2
AsCast_Overview_Nital        5.6  4.6  7.3
AsCast_Overview_Vilella      1.5  2.8  4.1
Q980_0h_WC_Detail_Nital      2.7  4.1  4.0
Q980_0h_WC_Detail_Vilella    0.6  0.5  0.8
Q980_0h_WC_Overview_Nital   -0.1 -0.2  0.0
Q980_0h_WC_Overview_Vilella  0.8  0.6  0.8
Q980_9h_AC_Detail_Nital      0.2  0.1  0.1
Q980_9h_AC_Detail_Vilella    0.2  0.1  0.2
Q980_9h_AC_Overview_Nital    1.1  1.2  1.1
Q980_9h_AC_Overview_Vilella -1.2 -1.4 -1.4
over5 per seed {0: 2, 1: 1, 2: 2} over2 {0: 4, 1: 5, 2: 5} plain MAE {0: 1.97, 1: 2.18, 2: 2.43}
mean-of-seeds signed -> abs MAE 2.19 seed range per roi mean 0.83

spearman(seed range of prediction, mean abs err) bse_low: SignificanceResult(statistic=0.6293706293706295, pvalue=0.028319671295760004)
seed 0 spearman(|fBSE-fSE|, bse_low err) 0.64  vs max(bse,se err) 0.86
seed 1 spearman(|fBSE-fSE|, bse_low err) 0.43  vs max(bse,se err) 0.76
seed 2 spearman(|fBSE-fSE|, bse_low err) 0.71  vs max(bse,se err) 0.9
```

Notes on the printout:
- "plain MAE" is the unweighted mean over the 12 regions, not the starter's specimen-macro mean; with four regions per specimen the two agree (2.43, 3.24, 3.60 for `bse_low`).
- "mean-of-seeds signed -> abs MAE" is the mean over regions of |mean signed error over the three seeds|. It is not an ensemble of probability maps.
- The review message quoted "0.63" (correlation 1) and "0.43-0.71" (correlation 2, y (a)). The y (b) values 0.86, 0.76 and 0.90 were printed but not quoted there.

## Other held-out results read (no new statistic computed)

During the same review, before this command: `results/e1/roi_results.csv` and `results/e1/table1.md` (seed 0), `results/e10/table1.md` and `results/e1_seeds012/table1.md` (seeds 0-2). `results/inner_check/summary.md` and `inner_crossfit_errors.csv` were also read; those are cross-fitted errors on training specimens, not held-out results.

## What this affects

- Seed disagreement is not in the preregistered candidate list; using it as a risk feature would be a deviation chosen after seeing that it ranks held-out error (0.63).
- Detector disagreement is the preregistered fallback feature and the subject of H4; its held-out rank correlations above were seen before E3 was run.
- The per-seed tables show which regions exceed 5 pp and that `bse_high` does not; any arm that skips `se_low` is motivated by these single-view results.

## Addendum: other looks at held-out results on 14 Dec (written 00:10 EST, 15 Dec 2026)

Looks made by the diagnostics and robustness work (not by the review above), listed so the README can disclose them too.

1. **Error maps, 18:51 EST** (`scripts/human_review_figs.py` -> `results/human_review/*.png`). Seed 0 outer models, held-out specimens, single views. Per-pixel error maps for AsCast_Overview_Nital (`se_low`), the BSE against SE comparison across regions (`2_bse_vs_se_opposite_signs.png`, which bears on H4), label offsets in Nital regions, and the dark SE rectangle in Q980_9h_AC_Overview_Nital. One statistic was computed: 88 % of `se_low` false-carbide pixels in AsCast_Overview_Nital lie on austenite (seed 0).
2. **Other-microscope robustness check, 20:14 EST** (`results/other_sem/summary.md`). The same 12 fields re-imaged on three other SEMs, each image scored only by models that never saw its specimen. Rank correlations of three preregistered E3 candidate features (TTA spread, uncertain share, threshold sensitivity) against the error were computed and read: 0.73, 0.78 and 0.77 pooled over 567 image-seed records; 0.59 within the VEGA3. This was before the E3 choices were fixed (23:40 EST, `logs/e3_choices_before_run.md`).
3. **Re-analysis of item 2, 23:41-23:45 EST** (a second review, read-only, after the E3 choices were fixed): within microscope x detector x dwell, weighted mean rank correlations 0.71 / 0.77 / 0.78; the worst image (file 190, VEGA3 fast BSE, AsCast_Detail_Vilella, about 80 pp) sits at the 43rd percentile of TTA spread and 75th of uncertain share; the Q980_9h_AC_Overview_Nital bias sits at the 29th-41st percentile of uncertain share.

What this affects: the E3 feature choice was made after item 2 had been seen, so any statement that a feature "ranks error well" on the other microscopes is post hoc. Running the stop rule on the other-microscope images is a post-hoc check, not an independent test.

`scripts/boundary_profile.py` (20:20 EST) uses labels and slow-scan images only, no model output, so it is not a look at held-out results.

Correction (15 Dec, 01:40 EST): in item 3 of the addendum above, file 190 is a fast BSE image of Q980_9h_AC_Detail_Vilella (per `results/other_sem/roi_results.csv`), not AsCast_Detail_Vilella. Its scores (43rd percentile of TTA spread, 75th of uncertain share) mean it was not strongly flagged.
