# When to stop SEM imaging (task 3.19)

**Headline (124 unused BSE quick/slow pairs of the SAME 12 regions, no new samples, no new specimens).** Four U-Nets read each quick scan; their disagreement decides whether to accept, pay for the slow scan, or refuse. The frozen rule cuts error from **5.12 to 3.32 pp** at **75% answered** (93/124) for **5.11 M µs** against 12.26 M µs for always slow, and beats random choice at equal slow count (region-exchange p = 0.037; the reviewer reports a within-state region-exchange p = 0.237 (and 0.051 for the macro-specimen version); this was not reproduced here, so it may mostly separate AsCast from the other states). **Safety failed:** **17 of 93 accepted answers (18.3%, 95% CI 9–29%)** are more than 5 pp wrong against our planned 5% limit; 12 of the 17 are at 5 kV.

**A free baseline found afterwards is about as good (post-hoc).** After seeing the results we tried "take the slow scan at 5 kV, the quick scan otherwise", which needs only the voltage in the file header: **3.18 pp, 100% answered, 4.90 M µs, 24 of 124 wrong (19%)**. It was not planned, so it is not part of the pre-registered verdict, but it matches the rule on error and cost and answers every pair. The rule's remaining edge is that it *abstains*: 17 wrong answers instead of 24, at the price of refusing 31 pairs. Per accepted answer it is no safer (18% vs 19% wrong). No claim is made about new specimens or alloys.

Data: HCCI SEM dataset, Bachmann et al. (2026), [Zenodo 21931379](https://doi.org/10.5281/zenodo.21931379), **CC BY 4.0**. The 4.3 GB raw dataset is not stored here; only compact prediction tables and 6 tiny 150×150 preview thumbnails are included.

## One-command reproduction

```sh
uv run reproduce.py          # verifies PLAN_sha1.txt, replays 124 unused + 12 known pairs, rewrites the audit files, runs assertions (~1 s)
uv run reproduce.py --plot   # also saves result319full.png
```

Without `uv`: `pip install -r requirements.txt`, then `python3 reproduce.py`. Notebook: `notebooks/01_replay_and_audit.ipynb` (needs `jupyter`; runs top to bottom in a few seconds, no downloads).
`reproduce.py` rebuilds pooled error, coverage, wrong count and cost for always quick, always slow, the rule, random (expectation), slow-at-5-kV and the training mean from `decision_trace_124.csv` alone and asserts that they equal the table below and `summary.json`.

## Main table: 124 unused BSE pairs (same 12 regions, new microscopes and voltages)

Four U-Nets (ResNet34 + EfficientNet-B3, 2 seeds each), each image read by the networks trained on the *other two* steel states. Nothing was retrained or tuned after freezing `full_test/PLAN_sha1.txt`. Pooled over pairs; CIs resample the 12 regions.

| Policy | Mean error, pp (95% CI) | Answered | Wrong / accepted | Wrong / all 124 | IoU | Cost (M µs) |
|---|---:|---:|---:|---:|---:|---:|
| Training mean (training folds only, no image) | 14.17 | 100% | 124 / 124 (100%) | 100% | – | 0 |
| Always quick | 5.12 (4.1–6.2) | 100% | 37 / 124 (30%) | 29.8% | 0.750 | 0.80 |
| Random, same slow count and refusals (expected) | 4.78 | 75% | 25.9 / 93 (28%) | 20.9% | – | 4.96 |
| *Post-hoc:* slow at 5 kV, quick otherwise | 3.18 | 100% | 24 / 124 (19%) | 19.4% | 0.827 | 4.90 |
| **Current rule (S0 disagreement)** | **3.32 (2.1–4.5)** | **75% (54–94%)** | **17 / 93 (18%, CI 9–29%)** | **13.7%** | 0.809 | **5.11** |
| Rule + familiarity, line (F) | 3.32 | 75% | 17 / 93 (18%, unchanged) | 13.7% | 0.809 | 5.11 |
| Rule + familiarity, fixed alarm (C) | 3.29 (2.0–4.7) | 60% | 15 / 74 (20%) | 12.1% | 0.818 | 6.76 |
| Always slow | 2.83 (1.9–3.7) | 100% | 21 / 124 (17%) | 16.9% | 0.843 | 12.26 |

Notes. Wrong = accepted and more than 5 pp off; both denominators shown. **IoU is averaged over accepted pairs only** (the image finally used), so it is not comparable across policies with different coverage. The training mean is the mean true carbide share of the 8 known regions of the *other two* specimens (27.5, 33.9, 38.9 pp for AsCast, Q980_0h_WC, Q980_9h_AC held out); it takes no image, so cost 0. The random row matches the rule's counts (accepted-quick, accepted-after-slow, 45 slow images in all) placed at random; its exact expected cost is 4.96 M µs, not the rule's 5.11 (Zeiss Gemini slow scans are dearer and the rule upgrades them most). The earlier statement "0 of 20,000 random draws as good" permuted pairs, not regions; only the region-exchange p = 0.037 counts (reviewer-reported within-state p = 0.237, not reproduced). If nothing were refused the rule's answers would average 3.82 pp (`summary.json`, `mae_all`), worse than slow-at-5-kV; the 3.32 pp is over its 75% accepted answers.

### Per specimen (equal weight per specimen, as in the organiser's `benchmark.py`)

Full rows, both denominators and IoU for every policy: `full_test/results/per_specimen_macro.csv`.

| Policy | Specimen | Answered | MAE (pp) | Wrong / accepted | Wrong / all |
|---|---|---:|---:|---:|---:|
| Current rule | AsCast | 28.6% (12/42) | 3.59 | 33.3% | 9.5% |
| | Q980_0h_WC | 100% | 3.39 | 14.3% | 14.3% |
| | Q980_9h_AC | 97.5% | 3.17 | 17.9% | 17.5% |
| | **mean of 3** | **75.4%** | **3.38** | **21.9%** | **13.8%** |
| Slow at 5 kV (post-hoc) | mean of 3 | 100% | 3.19 | 19.4% | 19.4% |
| Always slow | mean of 3 | 100% | 2.83 | 16.9% | 16.9% |
| Always quick | mean of 3 | 100% | 5.13 | 29.8% | 29.8% |
| Training mean | mean of 3 | 100% | 14.21 | 100% | 100% |

Averaging over specimens makes the rule look worse (21.9% wrong of accepted, not 18.3%) because it refuses 30 of 42 AsCast pairs and is nearly silent on the other two.

*Earlier 12-region Helios NanoLab 10 kV check (shown only beside the 124-pair test; the rule was chosen after seeing those errors):* 1.68 pp state-averaged (1.77 pooled), 10/12 accepted, **0 wrong among 10**, cost 3.91 M µs; always quick 2.40 pp (1 wrong), always slow 1.62 pp (0 wrong, 10.91 M µs); starter baselines 14.26–20.97 pp.

## Decision trace: when the extra scan helps, hurts or is wasted

`full_test/results/decision_trace_124.csv` has one row per pair (both errors, both costs, S0, risks, action, accepted, wrong stop, effect, refusal verdict). Of the 124 pairs the rule accepted 79 quick scans, upgraded 45, and refused 31.

| Upgrade effect (45 slow scans) | Pairs | Meaning |
|---|---:|---|
| helped | 20 | slow error below quick error, and at least one of them over 5 pp |
| wasted | 21 | quick and slow both within 5 pp: the extra scan changed nothing that mattered |
| hurt | 4 | slow error above quick error, with at least one over 5 pp |

Refusals (31): 18 were unneeded (the final answer would have been within 5 pp), 13 were justified.

## Why it failed (two separate mechanisms)

All numbers from `full_test/results/failure_diagnostics.json` and `summary.json`.

**1. The fitted gate is unstable (a calibration failure).** The rule predicts error as a + b·S0 with a and b fitted per held-out specimen on only 16 inner cross-fit points. The three fits are very different:

| Held-out specimen | a (pp) | slope b | S0 that triggers an upgrade | upgrades | refusals | wrong accepts |
|---|---:|---:|---:|---:|---:|---:|
| AsCast | 0.61 | 2.72 | 1.6 pp | 35 | 30 | 4 of 12 |
| Q980_0h_WC | 1.38 | 0.58 | 6.3 pp | 3 | 0 | 6 of 42 |
| Q980_9h_AC | 1.19 | 0.21 | 18.1 pp | 7 | 1 | 7 of 39 |

The slopes differ by 12.9×. So 30 of 31 refusals and 35 of 45 upgrades land on AsCast (coverage 28.6%), while the same rule needs 6 to 18 pp of disagreement before acting on the other two specimens, where it accepts large errors. The raw disagreement S0 with no per-specimen line is a better warning than the fitted risk: AUC for quick error > 3 pp is 0.71 vs 0.64, for > 5 pp 0.79 vs 0.73. The likely cause is that with so few inner points, one very different specimen in the inner fit flattens or steepens the line; this was not tested here.

**2. All four networks agree on about nothing at 5 kV (a blind spot).** Three of the worst wrong accepts are Q980_0h_WC overviews at 5 kV (reference 21.8, 21.8 and 26.5% carbide). The ensemble predicted 1.8%, 0.0% and 0.6%, with IoU 0.07, 0.00 and 0.02, so the networks agree with each other (S0 only 0.03 to 2.2 pp), risk looks low (1.4 to 2.7 pp) and errors of 20.1, 21.8 and 26.0 pp are accepted. No disagreement-based signal can catch an error all networks share. The slow scan of the same views was fine (0.1 to 4.2 pp error).

**Post-hoc idea only, not a result and not a rule:** the secondary-electron quick image of the same three views is accurate (0.7 to 2.2 pp error), and the disagreement |BSE quick − SE quick| has AUC 0.82 for quick BSE error > 5 pp on the 123 pairs that have an SE quick image (0.79 for > 3 pp). We found this after seeing the results and did not build or test a rule on it.

## Other results

- **5 kV dominates the failures:** 12 of 17 wrong accepts at 5 kV (12 of 33 accepted there, 36%); 16 of 17 were accepted straight from the quick image; VEGA3 has 8 of 17. Without 5 kV and VEGA3 (post-hoc): 2 of 44 accepted wrong (5%), error 1.82 pp.
- **Familiarity (S7, Q2) does not fix it:** AUC 0.71 for quick error > 3 pp (CI 0.59–0.82, p = 0.008), not better than S0 (0.64), 0.62 without the 3 regions that inspired it, 0.60 for > 5 pp, and 5 kV looks as familiar (0.89) as 10 kV (0.90). Version F changed 0 decisions; version C dropped 19 answers, raised cost 32% and the wrong share to 20%.
- **Reference masks (Q3):** mean edge offset −2.82 pp (CI −4.45 to −1.29, 2/12 positive), so not systematically too wide.
- **Exploratory detectors:** SE (128 pairs) 1.58 pp, 69% answered, 3/88 wrong; InLens (105 pairs, never in training) 3.48 pp, 68% answered, 11/71 wrong.
- **Independence:** only 12 regions (3 specimens) exist. The region-exchange p = 0.037 is modest evidence (the reviewer reports a within-state region-exchange p = 0.237 (and 0.051 for the macro-specimen version); this was not reproduced here); the difference to random within each state is −1.24 pp (CI −2.52 to −0.31). The regions are 3 states × 2 scales × 2 etchants of one alloy; no inference extends to new specimens or alloys.

## Files

`reproduce.py` (one-command replay and assertions) · `audit.py` (policies, trace, per-specimen table, diagnostics) · `notebooks/01_replay_and_audit.ipynb` · `requirements.txt` · `full_test/` (`PLAN.md`, `PLAN_sha1.txt`, `analyse.py`, `fam.py`, `edge.py`, `test/run.py`, `posthoc.py`, `maskdiag/run.py`, `results/summary.json`, `per_image.json`, `maskdiag.json`, `examples_thumbs.json`, `decision_trace_124.csv`, `per_specimen_macro.csv`, `failure_diagnostics.json`) · `policy.py`, `policy.json`, `roi_results.csv`, `selection.csv`, `out/res_gpu*.json` (earlier 12-region check).
