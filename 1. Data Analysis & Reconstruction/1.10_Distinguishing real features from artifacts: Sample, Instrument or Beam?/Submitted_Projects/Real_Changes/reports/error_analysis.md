# Where the submitted method goes wrong

Made by `scripts/experiments/error_analysis.py` (config version 0.6.0), with the current method: evidence measured with `[filters] compare = "parametric"` (one named transformation per pair of frames), the six rules defect, fringe_step, fringe_offset, drift, step, beam, and the submitted 5-model ensemble (config/cv). test (30): the labelled challenge recordings, answered out of fold (labels give the cause only). validation (120): synthetic seeds 21-24, never used for tuning, answered by a majority vote (labels give cause, kind and start frame). Start frames count from 0.

The groups are mechanical (true cause, answer, specimen, the rule that decided). The written explanations of the earlier version of this report were made for the earlier method and are kept in `reports/earlier-method/error_analysis.md`; they were not checked again.

## Groups

| group | what happens | test (30) | validation (120) | marked sure | rule that decided |
|---|---|---|---|---|---|
| D1 | Instrument found, wrong start frame | 0 | 3 | 3 of 3 | defect 2, drift 1 |
| D2 | Instrument found, wrong kind | 0 | 5 | 2 of 5 | fringe_offset 4, defect 1 |
| G2 | Graphene: instrument fault missed (said sample) | 0 | 2 | 0 of 2 | none 2 |
| G3 | Graphene: instrument fault read as beam damage | 0 | 1 | 0 of 1 | beam 1 |
| M1 | Other specimens: instrument fault missed (said sample) | 2 | 2 | 3 of 4 | none 4 |
| F1 | False alarm: sample read as an instrument fault | 0 | 2 | 1 of 2 | defect 1, fringe_offset 1 |

G = graphene, M = other specimens, B = beam, F = false alarm (wrong cause); D = right cause, wrong detail (validation (120) only).

## Summary

- Wrong cause: 2 of 30 on the test (30), 7 of 120 on the validation (120).
- Instrument found but kind or start frame wrong: 8 of 35 found instrument faults (validation (120)).
- Graphene: 3 of 7 wrong causes on the validation (120) (80 kV: 3, 200 kV: 0).
- Sure vs not sure: test (30): 2 wrong of 20 'sure', 0 wrong of 10 'not sure'; validation (120): 2 wrong of 92 'sure', 5 wrong of 28 'not sure'. So 5 of 9 wrong causes were marked 'not sure'; the 'sure' wrong ones are case-055 (M1), case-079 (M1), practice-22-023 (F1), practice-23-019 (M1). Of the 8 detail errors, 5 were marked 'sure'.

## What-if checks (in memory only, nothing adopted)

Each row re-decides every recording with the beam rule left out where the condition holds, then counts answers that become right (fixed) and answers that become wrong (broken).

| condition | test (30) fixed / broken | validation (120) fixed / broken | tuning (600) fixed / broken |
|---|---|---|---|
| no beam for bio if received dose < tolerated (12 e/A2) | 0 / 0 | 0 / 0 | 0 / 0 |
| no beam for graphene at 80 kV | 0 / 0 | 0 / 0 | 3 / 0 |

## Supporting numbers

Received dose (e/A2 over 5 frames), bio, tuning (600) + validation (120) (all 720 synthetic) and test (30):

| set | bio beam: min | bio not beam: max |
|---|---|---|
| 720 synthetic | 15.1 | 9.0 |
| test (30) | 15.0 | 9.0 |

Graphene, all 720 synthetic: 80 kV sample: 52, 80 kV instrument: 42, 80 kV beam: 0, 200 kV sample: 0, 200 kV instrument: 0, 200 kV beam: 81.

Defect scores (robust SDs; threshold 25 in the ensemble), all 720 synthetic:

| | column: median | column: max | column >= 25 | pixel: max | pixel >= 25 |
|---|---|---|---|---|---|
| labelled defect (58) | 23.1 | 762.7 | 28 | 449.3 | 50 |
| no defect (662) | 3.7 | 30.9 | 2 | 24.6 | 0 |

## Every case

Ratios are value / threshold (of the model that answered, or for a vote of the first model that gave the winning answer): 1 or more fires; the first in the order defect, fringe_step, fringe_offset, drift, step, beam decides. Dose rate in e/A2/s; received dose over 5 frames.

### case-055 - test (30), wrong cause, group M1

- bio, 300 kV, dose rate 0.9, received 9.0, 4995 counts/px
- true: instrument; program: sample (nothing left to explain), **sure**, decided by rule **none** (model 4)
- ratios: defect 0.33, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step 0.35, beam 0.75
- gradual change 0.1039 (beam_change of the single model 0.125)
- figure: `reports/errors_case-055.png`

### case-079 - test (30), wrong cause, group M1

- bio, 300 kV, dose rate 0.265, received 2.7, 9323 counts/px
- true: instrument; program: sample (nothing left to explain), **sure**, decided by rule **none** (model 2)
- ratios: defect 0.39, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step 0.23, beam 0.22
- gradual change 0.0398 (beam_change of the single model 0.125)
- figure: `reports/errors_case-079.png`

### practice-21-009 - validation (120), wrong cause, group M1

- si, 200 kV, dose rate 7.084, received 70.8, 2056 counts/px
- true: instrument (focus, frame 4); program: sample (nothing left to explain), **not sure**, decided by rule **none** (vote, votes sample:5)
- ratios: defect 0.17, fringe_step 0.23, fringe_offset 0.86, drift 0.00, step 0.22, beam 0.00
- gradual change 0.0765 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-21-009.png`

### practice-21-017 - validation (120), wrong cause, group G2

- gr, 80 kV, dose rate 673.721, received 6737.2, 17595 counts/px
- true: instrument (astigmatism, frame 2); program: sample (nothing left to explain), **not sure**, decided by rule **none** (vote, votes sample:5)
- ratios: defect 0.37, fringe_step 0.00, fringe_offset 0.60, drift 0.00, step -0.34, beam 0.00
- gradual change 0.0402 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-21-017.png`

### practice-21-022 - validation (120), wrong onset, group D1

- si, 200 kV, dose rate 16.222, received 162.2, 1826 counts/px
- true: instrument (defect, frame 2); program: instrument (detector defect, frame 3), **sure**, decided by rule **defect** (vote, votes instrument:5)
- ratios: defect 1.79, fringe_step 0.17, fringe_offset 0.30, drift 0.00, step -1.59, beam 0.00
- gradual change 0.0000 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-21-022.png`

### practice-22-001 - validation (120), wrong cause, group F1

- bio, 300 kV, dose rate 0.362, received 3.6, 4924 counts/px
- true: sample; program: instrument (detector defect, frame 3), **not sure**, decided by rule **defect** (vote, votes instrument:5)
- ratios: defect 1.12, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step 0.15, beam 0.11
- gradual change 0.0135 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-22-001.png`

### practice-22-023 - validation (120), wrong cause, group F1

- sto, 200 kV, dose rate 24.255, received 242.5, 2008 counts/px
- true: sample; program: instrument (drift missing from the stage log, frame 1), **sure**, decided by rule **fringe_offset** (vote, votes instrument:5)
- ratios: defect 0.35, fringe_step 0.10, fringe_offset 2.77, drift 0.00, step -3.66, beam 0.00
- gradual change 0.1240 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-22-023.png`

### practice-23-006 - validation (120), wrong kind and onset, group D2

- sto, 200 kV, dose rate 10.239, received 102.4, 2207 counts/px
- true: instrument (focus, frame 4); program: instrument (drift missing from the stage log, frame 3), **sure**, decided by rule **fringe_offset** (vote, votes instrument:5)
- ratios: defect 0.32, fringe_step 0.88, fringe_offset 2.08, drift 0.00, step -4.79, beam 0.00
- gradual change 0.0000 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-23-006.png`

### practice-23-008 - validation (120), wrong kind, group D2

- si, 200 kV, dose rate 38.963, received 389.6, 752 counts/px
- true: instrument (focus, frame 2); program: instrument (drift missing from the stage log, frame 2), **sure**, decided by rule **fringe_offset** (vote, votes instrument:5)
- ratios: defect 0.25, fringe_step 0.20, fringe_offset 1.80, drift 0.00, step -0.40, beam 0.00
- gradual change 0.0863 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-23-008.png`

### practice-23-010 - validation (120), wrong cause, group G3

- gr, 80 kV, dose rate 601.761, received 6017.6, 16532 counts/px
- true: instrument (astigmatism, frame 2); program: beam (gradual change of the specimen), **not sure**, decided by rule **beam** (vote, votes beam:5)
- ratios: defect 0.30, fringe_step 0.00, fringe_offset 0.50, drift 0.03, step 0.89, beam 2.36
- gradual change 0.2949 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-23-010.png`

### practice-23-012 - validation (120), wrong kind and onset, group D2

- si, 200 kV, dose rate 57.605, received 576.0, 2607 counts/px
- true: instrument (astigmatism, frame 3); program: instrument (drift missing from the stage log, frame 2), **not sure**, decided by rule **fringe_offset** (vote, votes instrument:5)
- ratios: defect 0.21, fringe_step 0.68, fringe_offset 1.60, drift 0.00, step -0.46, beam 0.00
- gradual change 0.0007 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-23-012.png`

### practice-23-018 - validation (120), wrong cause, group G2

- gr, 80 kV, dose rate 391.455, received 3914.5, 27578 counts/px
- true: instrument (astigmatism, frame 3); program: sample (nothing left to explain), **not sure**, decided by rule **none** (vote, votes sample:5)
- ratios: defect 0.32, fringe_step 0.00, fringe_offset 0.56, drift 0.00, step 0.17, beam 0.00
- gradual change 0.0391 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-23-018.png`

### practice-23-019 - validation (120), wrong cause, group M1

- si, 200 kV, dose rate 31.247, received 312.5, 2641 counts/px
- true: instrument (focus, frame 4); program: sample (nothing left to explain), **sure**, decided by rule **none** (vote, votes sample:5)
- ratios: defect 0.38, fringe_step 0.41, fringe_offset 0.58, drift 0.00, step 0.19, beam 0.00
- gradual change 0.0083 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-23-019.png`

### practice-24-002 - validation (120), wrong onset, group D1

- bio, 300 kV, dose rate 0.245, received 2.5, 8806 counts/px
- true: instrument (defect, frame 1); program: instrument (detector defect, frame 0), **sure**, decided by rule **defect** (vote, votes instrument:5)
- ratios: defect 6.11, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step -1.12, beam 0.00
- gradual change 0.0000 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-24-002.png`

### practice-24-007 - validation (120), wrong kind and onset, group D2

- si, 200 kV, dose rate 32.421, received 324.2, 2100 counts/px
- true: instrument (drift, frame 1); program: instrument (detector defect, frame 3), **not sure**, decided by rule **defect** (vote, votes instrument:5)
- ratios: defect 1.23, fringe_step 0.15, fringe_offset 1.80, drift 0.00, step -2.02, beam 0.00
- gradual change 0.0000 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-24-007.png`

### practice-24-022 - validation (120), wrong kind, group D2

- sto, 200 kV, dose rate 11.738, received 117.4, 1751 counts/px
- true: instrument (focus, frame 2); program: instrument (drift missing from the stage log, frame 2), **not sure**, decided by rule **fringe_offset** (vote, votes instrument:5)
- ratios: defect 0.34, fringe_step 0.72, fringe_offset 1.76, drift 0.00, step -3.53, beam 0.00
- gradual change 0.2169 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-24-022.png`

### practice-24-025 - validation (120), wrong onset, group D1

- bio, 300 kV, dose rate 0.219, received 2.2, 6395 counts/px
- true: instrument (drift, frame 4); program: instrument (drift missing from the stage log, frame 2), **sure**, decided by rule **drift** (vote, votes instrument:5)
- ratios: defect 0.46, fringe_step 0.00, fringe_offset 0.00, drift 1.42, step 6.75, beam 2.75
- gradual change 0.3441 (beam_change of the single model 0.125)
- figure: `reports/errors_practice-24-025.png`
