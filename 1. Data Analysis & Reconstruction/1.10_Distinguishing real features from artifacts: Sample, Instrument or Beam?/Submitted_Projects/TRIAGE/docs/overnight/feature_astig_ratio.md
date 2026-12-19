# Feature test: astigmatism step from the spectrum ratio (`astig_ratio`)

**Result: helps only the GRU, and only in its protein-only form. No gain for the rule list, LR-A+kV+dose or KNN V3.**
In the GRU the protein-only form fixes the target case (protein instrument 055) in every seed set tried (5 of 5),
with no new errors: 23/30 -> 24-25/30, mean official-style over 5 seed sets **79.5 -> 86.1**. Sim CV does not move
(0.824 -> 0.824), so the simulated data does not back the gain strongly. As expected from the brief, most sim
astigmatism steps are too small to see.

Feature: elliptical Thon rings appearing between frames give a two-fold (cos 2θ) pattern in the ratio of the two
frames' spectra; the radial profile is removed first so focus and fading cancel ([Fernando & Fuller 2007](https://pubmed.ncbi.nlm.nih.gov/17067820/);
[Yan, Li & Jiang 2017](https://pubmed.ncbi.nlm.nih.gov/27838367/); Rohou & Grigorieff 2015 CTFFIND4). Case value = second-largest frame-pair value.
Real protein: 055 = 14.5, every other real protein case <= 4.3. Sim protein: instrument max 11.3, the rest <= 5.3.
Forms: **plain**; **log**; **bio** = log on protein only, 0 elsewhere.

## Results (train 300 sim, settings by sim 5-fold CV, scored once on 30 real)
| Model | Variant | Sim CV F1 | Real | Official-style | Instr. recall | Cases changed vs baseline |
|---|---|---|---|---|---|---|
| Rule list + kV/dose | baseline | 0.717 | 25/30 | 82.8 | 0.80 | |
| | + "protein & astig > T -> instrument" (either placement) | 0.717 | 25/30 | 82.8 | 0.80 | none: sim fit turns the rule off, and 055 is already right here |
| LR-A + kV + dose | baseline | 0.812 | 23/30 | 78.7 | 0.40 | |
| | + plain | 0.812 | 23/30 | 78.7 | 0.40 | none |
| | + log | 0.815 | 23/30 | 78.7 | 0.40 | none |
| | + bio | 0.803 | 21/30 | 65.5 | 0.30 | breaks gr 011, bio 085; 055 sample -> beam |
| KNN V3 | baseline | 0.823 | 23/30 | 78.6 | 0.40 | |
| | + plain | 0.826 | 24/30 | 85.7 | 0.50 | fixes 055, but only at k <= 7 (see below) |
| | + log | 0.816 | 22/30 | 74.9 | 0.50 | fixes Si 020; breaks MOF 052, bio 085 |
| | + bio | 0.813 | 23/30 | 84.4 | 0.60 | fixes 055, 079; breaks Au 014, bio 085 |
| Tiny GRU | baseline | 0.824 | 23/30 | 78.7 | 0.40 | |
| | + plain (9th step feature) | 0.827 | 24/30 | 85.7 | 0.60 | fixes Au 045, bio 055; breaks Au 009 |
| | **+ bio** | 0.824 | **24/30** | **85.4** | 0.50 | **fixes bio 055 only** |

## Stability checks
- **GRU, 5 seed sets of 5-seed ensembles** (`gru_seed_check.txt`): baseline mean 79.5 (055 right 0/5);
  plain mean 81.3 (055 right 2/5, range 76.9-87.4, so it's noisy); **bio mean 86.1, range 85.4-87.2, 055 right 5/5**.
  Strict sim CV picks plain (0.827 vs 0.824), but plain's gain is seed luck; the bio form is the steady one.
- **KNN plain** fixes 055 only at k = 3-7. Averaged over k = 3..21 it scores 77.2 vs the baseline's 78.8 (`ksens.txt`). Not a real gain.

## What to take from it
- The feature does see 055 clearly on real data, but sim has almost no visible astigmatism steps, so models trained on
  sim mostly don't learn it. The GRU with the protein-only column is the exception and it meets the protocol bar
  (target case flips, no new errors, sim CV not lower). Treat it as a likely but weakly supported gain, since it rests on one real case.
- Rule list: nothing to gain here. With the kV+dose gate, 055 is already called instrument (low dose, contrast changed).
  Its two remaining protein errors (031, 085, both samples) have astig 2.1 and 4.3, so no threshold would fix them.
- LR: weights on the feature stay near 0 (|w| <= 0.13); the bio form hurts.

Files: `overnight/feature_astig_ratio/` (`run_astig.py [rule|lr|knn|gru]`, `log_*.txt`, `results_*.json` with per-case
predictions, `ksens.py`/`ksens.txt`, `gru_seed_check.py`/`.txt`).
