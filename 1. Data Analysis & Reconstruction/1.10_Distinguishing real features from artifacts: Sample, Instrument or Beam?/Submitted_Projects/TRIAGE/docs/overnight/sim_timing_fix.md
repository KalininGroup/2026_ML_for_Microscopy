# Sim timing fix (overnight 16-17 Dec)

**Result: the fix works on the data, but it doesn't improve the two models.** The protein contrast jump now sits at
frame pair 2->3 in the sim, like in all 7 real protein dev cases. LR-A+kV+dose gives exactly the same real predictions
(23/30, 78.7). The GRU is no better (official 73.2 vs 78.7 in the single protocol run; within seed noise).
One side result: the plain logistic regression on the 40 GRU numbers, which reads each frame pair at a fixed
position, went from 23/30 (75.5) to 24/30 (85.8), and from 4/7 to 6/7 on protein.

## What changed
- `New_folder_3/gen/make_series_v2.py`: copy of gen_v2 with one `tem.step(40)` (2 s) after `fresh_specimen()`,
  before frame 0. Nothing else changes. New_folder_1/2 untouched.
- Sim protein cases with the largest contrast jump at pair 2->3: before 0/73 (72 at 3->4), now **68/73** (real 7/7).
- Beam onset: frame 0 now already has 2 s of dose. High-dose MOF loses its big first-pair contrast drop
  (log contrast -0.20 -> -0.06 on one test case); median sim MOF pairs now -0.03/-0.04/-0.02/-0.04, real
  0.00/-0.02/-0.03/-0.03. Graphene and protein beam signals barely change. Nothing looked worse than the real data.

## Data (`New_folder_3/`)
- `syn04/`: 200 cases, `make_balanced.py` seed 2026: same case plan (class, specimen, artifact, onset, dose,
  counts, defocus, thickness) as New_folder_2.
- `syn03/`: 100 cases, `gen/make_from_truth.py`: same case plan as New_folder_1, read from its truth_details.
- Not identical: stage moves, drift vectors, artifact sizes and noise are new draws. The shot-noise sampler uses a
  varying number of random numbers per image, so a changed image moves every later draw ("same seed" can't
  reproduce them). New_folder_1's own generator also drew the specimen from that stream, hence make_from_truth.

## Results on the 30 real dev cases (trained on 300 sim, settings by sim 5-fold CV)
| Model | Sim CV | Real right | Official | Instr. recall | Bio |
|---|---|---|---|---|---|
| LR-A+kV+dose, old sim | 81% | 23/30 | 78.7 | 0.40 | |
| LR-A+kV+dose, fixed sim | 83% | 23/30 | 78.7 | 0.40 | same predictions |
| GRU, old sim | F1 0.82 | 23/30 | 78.7 | 0.40 | 5/7 |
| GRU, fixed sim | F1 0.83 | 23/30 | 73.2 | 0.60 | 4/7 |
| Flat LR (40 numbers), old sim | F1 0.75 | 23/30 | 75.5 | 0.50 | 4/7 |
| Flat LR (40 numbers), fixed sim | F1 0.72 | 24/30 | 85.8 | 0.70 | 6/7 |

GRU flips (8 cases, 4 each way): gained 014 Au sample, 020 Si instr, 045 Au instr, 079 bio instr;
lost 009 Au sample, 011 gr instr, 031 bio sample, 050 bio beam (-> sample; this costs the most in the contested score).

Seed check (5 seed sets x 5 seeds, `seedcheck.txt`), GRU official-style mean (range):
old sim 81.4 (78.7-82.6), 24.4/30 · fixed sim with CV-chosen settings 78.9 (68.3-85.0), 24.6/30 ·
fixed sim with the old settings 82.3 (76.9-86.0), 26.2/30. The new CV pick (weight decay 1e-4, 800 epochs) is
much noisier; with the old settings the fixed sim is about +2 cases but only +1 official point. Not a clear win.

## Takeaway
Keep New_folder_3 as the better-matched sim (it fixes a real mismatch, sim CV is equal or higher), but don't
expect a score gain from it alone. The flat LR result (85.8) is a single run on 30 cases and its sim CV dropped,
so treat it as a lead, not a result.

Files: `overnight/sim_timing_fix/` (scripts `*_tf.py`, `feat_noad.py`, `steps_timefix.csv`, results, predictions,
check_protein_jump.py, check_beam_onset.py).
