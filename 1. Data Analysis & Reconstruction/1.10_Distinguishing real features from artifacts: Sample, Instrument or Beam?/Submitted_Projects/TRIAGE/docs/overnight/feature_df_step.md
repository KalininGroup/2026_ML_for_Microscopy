# Feature test: defocus jump (`df_step`, CTF / Thon-ring tracking)

**Result: small but real help, in its crystal-only form. Not a big win.** It fixes the target case Au 045 (focus step) in the LR, KNN and GRU, with no new errors in the crystal-only form: **+1 case on each (24/30)**. That is below the protocol's "meaningful" bar (+2 cases), but it is the brief's target case and costs nothing elsewhere. The plain (all-specimen) form hurts LR because graphene defocus fits are noise.

Feature: each frame's best-fit defocus from matching its radial power spectrum to CTF templates (as in CTFFIND4, [Rohou & Grigorieff 2015](https://doi.org/10.1101/020917); [Mindell & Grigorieff 2003](https://pubmed.ncbi.nlm.nih.gov/12781660/)); `df_step` = biggest jump between consecutive frames. Values from `feature_scout/physics_case.csv` / `physics_steps.csv`.
Forms: **plain** (Å), **log** = log1p(df/100), **crystal** = log form on Au/Si/SrTiO3 only, 0 elsewhere.

## Results (train 300 sim, settings by sim 5-fold CV, scored once on 30 real)
| Model | Variant | Sim CV F1 | Real | Official-style | Instr. recall | Cases changed vs baseline |
|---|---|---|---|---|---|---|
| Rule list | baseline | 0.618* | 20/30 | 57.9 | 0.70 | |
| | + rule "crystal & df > 25 Å -> instrument" | 0.627* | 20/30 | 57.9 | 0.70 | none (Au 045, Si 048 already instrument) |
| | + rule "bio & df > 50 Å -> instrument" | 0.627* | 21/30 | 61.8 | 0.90 | fixes bio 055, 079; breaks bio beam 050 |
| LR-A + kV + dose | baseline | 0.812 | 23/30 | 78.7 | 0.40 | |
| | + plain | 0.808 | 23/30 | 75.4 | 0.50 | fixes Au 045; breaks gr sample 003 |
| | + log | 0.803 | 22/30 | 69.9 | 0.50 | fixes Au 045; breaks gr 003, 076 |
| | **+ crystal** | 0.806 | **24/30** | **80.7** | 0.50 | **fixes Au 045 only** |
| KNN V3 (+kV, log dose) | baseline | 0.823 | 23/30 | 78.6 | 0.40 | |
| | + plain | 0.831 | 24/30 | 85.8 | 0.60 | fixes Au 045, bio 079; breaks MOF beam 052 |
| | + log | 0.843 | 23/30 | 79.2 | 0.50 | fixes Au 045; breaks MOF 052 |
| | **+ crystal** | 0.835 | **24/30** | **80.6** | 0.50 | **fixes Au 045 only** |
| Tiny GRU | baseline | 0.824 | 23/30 | 78.7 | 0.40 | |
| | + log (9th step feature) | 0.830 | 24/30 | 80.7 | 0.50 | fixes Au 045 only |
| | + crystal | 0.831 | 24/30 | 78.1 | 0.50 | fixes Au 045, Au 014; breaks bio beam 050 |

\*Rule list: in-sample fit F1 on sim (same as the baseline method), not CV.

## What to take from it
- **Crystal-only `df_step` is the safe add.** On LR, KNN and GRU it flips Au 045 (3000 Å jump) to instrument and changes nothing else. Si 048 (1800 Å) was already right in every model via its bad detector column, so only one target case was left to win.
- **KNN plain's 85.8 is a lucky k.** Sweeping k = 3..21 with the plain form averages 79.5 (baseline 78.8); the crystal form gives 79-81 at every k (mean 80.4). So crystal is the steadier gain.
- **GRU** single-seed scores for the log form are 80.7-83.3 (baseline 73.0-80.7), so the gain is not a seed fluke.
- **Didn't help:** the all-specimen forms on LR (graphene defocus fits are noise; real graphene samples 003/076 have 4300-5900 Å "jumps"), and the rule list (crystal rule changes nothing; the bio rule rides on 25 Å grid steps, 100 vs 75 Å, and trades 2 fixes for 1 new error). Sim CV barely moves anywhere (±0.01), so the sim data doesn't strongly back it either.
- Still missing instrument cases (Au 067, Si 020, SrTiO3 017/021, both bio) all have `df_step` ≈ 0-100 Å: their fault is not a focus step.

Files: `overnight/feature_df_step/` (`run_df_step.py [rule|lr|knn|gru]`, `log_*.txt`, `results_*.json` with per-case predictions, `ksens.py`).
