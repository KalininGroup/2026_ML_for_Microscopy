# Where the program goes wrong

Made by `error_analysis.py` (config version 0.6.0). Validation: 30 labelled challenge series (labels give the cause only). Synthetic test: practice seeds 21-24, 120 series, never used for tuning (labels give cause, kind and start frame). Start frames count from 0.

## Failure modes

| mode | what happens | validation | synthetic test | marked sure | rung / threshold responsible |
|---|---|---|---|---|---|
| G1 | Graphene at 80 kV: the measurement breaks | 0 | 2 | 0 of 2 | measurement (origin/filters.py), not a threshold |
| G2 | Graphene at 80 kV: faint optics step hidden in noise | 0 | 2 | 0 of 2 | step (`step_gap`, `step_t`) and faint (`faint_step_gap`) |
| G3 | Graphene at 80 kV: optics step read as gradual damage | 0 | 2 | 1 of 2 | beam (`beam_change`) and the rung order (beam before faint) |
| B1 | Apoferritin (bio): gradual change just above threshold at a low dose | 2 | 0 | 0 of 2 | beam (`beam_change`, and where the dose rule applies in decide.py) |
| F1 | False alarm: defect test on a column score | 0 | 1 | 0 of 1 | defect (`defect_sigmas`) |
| F2 | False alarm: fringe offset on a crystal sample | 0 | 1 | 1 of 1 | fringe_offset (`fringe_offset`) |
| D1 | Instrument found, wrong start frame | 0 | 3 | 3 of 3 | onset estimators in origin/evidence.py |
| D2 | Instrument found, wrong kind: defect test fires first | 0 | 1 | 0 of 1 | defect (`defect_sigmas`) and rung order |
| D3 | Instrument found, wrong kind: focus step read as fringe offset | 0 | 1 | 0 of 1 | fringe_step (`fringe_misfit`, `fringe_contrast`) |

G = graphene, B = beam, F = false alarm (wrong cause); D = right cause, wrong detail (synthetic test only).

## Summary

- Wrong cause: 2 of 30 on validation, 8 of 120 on the synthetic test.
- Instrument found but kind or start frame wrong: 5 of 34 found instrument faults (synthetic test).
- Graphene causes 6 of 8 wrong causes on the synthetic test, all of them real instrument faults at 80 kV (missed or called beam).
- Sure vs not sure: validation: 0 wrong of 22 'sure', 2 wrong of 8 'not sure'; test: 2 wrong of 92 'sure', 6 wrong of 28 'not sure'. So 8 of 10 wrong causes were marked 'not sure' (good); the 'sure' wrong ones are practice-22-023 (F2), practice-23-010 (G3). Of the 5 detail errors, 3 were marked 'sure'.

## Failure modes in detail

### G1. Graphene at 80 kV: the measurement breaks (2: practice-21-003, practice-24-027)

- **Evidence:** The pair numbers ('free', 'smear') run to minus hundreds or thousands instead of 0..1. In `filters._unexplained` the signal is `max(y.var() - noise, 1e-9)`; at 80 kV graphene has so little contrast that the low-passed frame variance is barely above the counting noise (measured: 1.3-1.7 times the noise), so the signal is clamped near zero and the fraction explodes. Step and faint ratios become large negative numbers and nothing fires. The step itself is not faint: in practice-21-003 the lattice appears only in frame 4 (see its figure), plain to the eye.
- **Responsible:** measurement (origin/filters.py), not a threshold.
- **What would need to change:** Flag a series as 'unmeasurable' when frame variance / noise is below about 2 and report 'not sure' (already the case, via `never_sure`); or measure on a larger area / lower cut-off so the signal is above the noise. A threshold change cannot fix this.

### G2. Graphene at 80 kV: faint optics step hidden in noise (2: practice-21-017, practice-23-018)

- **Evidence:** Numbers are valid but the step pattern is at the level of the pair-to-pair scatter: the step gap is negative (some pair beside the step differs more than some pair across it), and the faint test also has a negative gap.
- **Responsible:** step (`step_gap`, `step_t`) and faint (`faint_step_gap`).
- **What would need to change:** Lowering the thresholds would also fire on graphene sample cases, whose scatter is the same size (guess, based on the 'never_sure' note in config.toml: sample right in only 33 of 49 practice cases). Needs stronger evidence, e.g. a test on the power spectrum (Thon rings / astigmatism) - a guess, not tried.

### G3. Graphene at 80 kV: optics step read as gradual damage (2: practice-23-010, practice-24-019)

- **Evidence:** The free-filter loss grows across the series and the 'gradual' fit absorbs the step; beam fires before faint is reached. In all 720 practice series (seeds 1-24) every graphene beam case is at 200 kV and every 80 kV graphene case is sample or instrument.
- **Responsible:** beam (`beam_change`) and the rung order (beam before faint).
- **What would need to change:** A specimen-and-voltage rule (no beam damage for graphene at 80 kV) would stop the beam call. Physically plausible: 80 kV is below the knock-on threshold usually quoted for graphene (about 86 kV) - this is background knowledge, not checked against the simulator code. The cases would then fall to 'sample' (still wrong, but 'not sure') unless G2 is also solved.

### B1. Apoferritin (bio): gradual change just above threshold at a low dose (2: case-055, case-085)

- **Evidence:** The gradual change is just above `beam_change` (ratio 1.08-1.10), so the dose check is skipped: dose is only consulted when the change is between `faint_change` and `beam_change`. Both received about 9 e/A2, below the 12 e/A2 the config says protein tolerates. In practice every bio beam case received at least 15 e/A2 and every bio sample/instrument case at most 9 e/A2.
- **Responsible:** beam (`beam_change`, and where the dose rule applies in decide.py).
- **What would need to change:** Apply the dose rule to bio above `beam_change` too (no beam call if the received dose is below the tolerated dose). See the what-if table: it fixes both validation errors and changes no practice answer.

### F1. False alarm: defect test on a column score (1: practice-22-001)

- **Evidence:** The column score of a clean series passes 25 robust SDs. `evidence.defects` itself picks the onset with column/12 vs pixel/25, so columns are treated as twice as strong there, yet decide uses one threshold (25) for both.
- **Responsible:** defect (`defect_sigmas`).
- **What would need to change:** Not a clean threshold fix: column-only scores (pixel below 25) in practice are 27.9 and 33.9 for real defects and 28.0 and 30.9 for clean series, so they overlap. A column threshold of about 31 would remove both false alarms and lose one real defect (practice-03-010). Needs a better column statistic.

### F2. False alarm: fringe offset on a crystal sample (1: practice-22-023)

- **Evidence:** The fringes sit 9.4 readout errors from the logged place (threshold 3.4); the plain drift test agrees (gain 0.33, explained 0.49, both above threshold, but masked for crystals). So the frames really do move more than the log says. Why a 'sample' series does this is unknown - a guess: the simulator's sample change in this case includes a shift.
- **Responsible:** fringe_offset (`fringe_offset`).
- **What would need to change:** Probably none at the threshold (the offset is 2.8 times it). Look at the series first.

### D1. Instrument found, wrong start frame (3: practice-21-022, practice-24-002, practice-24-025)

- **Evidence:** Kind right, onset off. The defect onset comes from the best ratio over start frames in `evidence.defects`; the drift onset from the best gain over 'last good' frames.
- **Responsible:** onset estimators in origin/evidence.py.
- **What would need to change:** Onset estimators would need their own check on practice data; no threshold involved.

### D2. Instrument found, wrong kind: defect test fires first (1: practice-24-007)

- **Evidence:** A marginal defect score (ratio about 1.2) decides before the fringe-offset test, which would have named the right kind.
- **Responsible:** defect (`defect_sigmas`) and rung order.
- **What would need to change:** Same as F1 (practice-24-007 is the 30.9 column score).

### D3. Instrument found, wrong kind: focus step read as fringe offset (1: practice-23-008)

- **Evidence:** fringe_step stays below 1 (0.78) and fringe_offset fires next. A guess: a focus change shifts the fringe phase, which the offset test reads as a move.
- **Responsible:** fringe_step (`fringe_misfit`, `fringe_contrast`).
- **What would need to change:** Unclear; one case only.

## What-if checks (in memory only, nothing adopted)

Each row re-decides every case with the beam rung skipped where the rule holds, then counts answers that become right (fixed) and answers that become wrong (broken). Tuning = practice seeds 1-20.

| rule | validation fixed / broken | synthetic test fixed / broken | tuning fixed / broken |
|---|---|---|---|
| B1: no beam for bio if received dose < tolerated (12 e/A2) | 2 / 0 | 0 / 0 | 0 / 0 |
| G3: no beam for graphene at 80 kV | 0 / 0 | 0 / 0 | 5 / 0 |

On the synthetic test G3 removes the beam call but both cases fall to 'sample', still wrong; on the tuning seeds it fixes 5 wrong beam calls and breaks none.

## Supporting numbers

Received dose (e/A2 over 5 frames), bio, all 720 practice series (seeds 1-24) plus validation:

| set | bio beam: min | bio not beam: max |
|---|---|---|
| practice | 15.1 | 9.0 |
| validation | 15.0 | 9.0 |

Graphene, all 720 practice series (seeds 1-24): 80 kV sample: 52, 80 kV instrument: 42, 80 kV beam: 0, 200 kV sample: 0, 200 kV instrument: 0, 200 kV beam: 81. Broken measurement (G1 sign) in 10 graphene series, all at 80 kV; in other specimens: 0.

Defect scores (robust SDs; threshold 25 for both), all 720 practice series (seeds 1-24):

| | column: median | column: max | column >= 25 | pixel: max | pixel >= 25 |
|---|---|---|---|---|---|
| labelled defect (58) | 23.1 | 762.7 | 28 | 449.3 | 50 |
| no defect (662) | 3.7 | 30.9 | 2 | 24.6 | 0 |

## Every case

Ratios are value / threshold: 1 or more fires; the first in the order defect, fringe_step, fringe_offset, drift, step, beam, faint decides. Dose rate in e/A2/s; received dose over 5 frames.

### case-055 - validation, wrong cause, mode B1

- bio, 300 kV, dose rate 0.9, received 9.0, 4995 counts/px
- true: instrument; program: beam (gradual change of the specimen), **not sure**, decided by rung **beam**
- ratios: defect 0.33, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step -0.18, beam 1.08, faint 1.27
- gradual change 0.0549 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_case-055.png`

### case-085 - validation, wrong cause, mode B1

- bio, 300 kV, dose rate 0.895, received 8.9, 5660 counts/px
- true: sample; program: beam (gradual change of the specimen), **not sure**, decided by rung **beam**
- ratios: defect 0.52, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step -0.12, beam 1.10, faint 0.05
- gradual change 0.0561 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_case-085.png`

### practice-21-003 - test, wrong cause, mode G1

- gr, 80 kV, dose rate 716.193, received 7161.9, 12234 counts/px
- true: instrument (focus, frame 4); program: sample (nothing left to explain), **not sure**, decided by rung **none**
- ratios: defect 0.34, fringe_step 0.00, fringe_offset 0.47, drift 0.02, step -251, beam 0.00, faint -115525
- gradual change 0.0000 (beam_change 0.0508); measurement broken: yes
- figure: `results/errors_practice-21-003.png`

### practice-21-017 - test, wrong cause, mode G2

- gr, 80 kV, dose rate 673.721, received 6737.2, 17595 counts/px
- true: instrument (astigmatism, frame 2); program: sample (nothing left to explain), **not sure**, decided by rung **none**
- ratios: defect 0.37, fringe_step 0.00, fringe_offset 0.60, drift 0.00, step -0.31, beam 0.37, faint -3.04
- gradual change 0.0189 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-21-017.png`

### practice-21-022 - test, wrong onset, mode D1

- si, 200 kV, dose rate 16.222, received 162.2, 1826 counts/px
- true: instrument (defect, frame 2); program: instrument (detector defect, frame 3), **sure**, decided by rung **defect**
- ratios: defect 1.79, fringe_step 0.59, fringe_offset 0.30, drift 0.00, step -0.91, beam 0.00, faint -1.00
- gradual change 0.0000 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-21-022.png`

### practice-22-001 - test, wrong cause, mode F1

- bio, 300 kV, dose rate 0.362, received 3.6, 4924 counts/px
- true: sample; program: instrument (detector defect, frame 3), **not sure**, decided by rung **defect**
- ratios: defect 1.12, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step -0.01, beam 0.02, faint 0.02
- gradual change 0.0011 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-22-001.png`

### practice-22-023 - test, wrong cause, mode F2

- sto, 200 kV, dose rate 24.255, received 242.5, 2008 counts/px
- true: sample; program: instrument (drift missing from the stage log, frame 1), **sure**, decided by rung **fringe_offset**
- ratios: defect 0.35, fringe_step 0.32, fringe_offset 2.77, drift 0.00, step -0.87, beam 0.00, faint -3.78
- gradual change 0.0036 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-22-023.png`

### practice-23-008 - test, wrong kind, mode D3

- si, 200 kV, dose rate 38.963, received 389.6, 752 counts/px
- true: instrument (focus, frame 2); program: instrument (drift missing from the stage log, frame 2), **not sure**, decided by rung **fringe_offset**
- ratios: defect 0.25, fringe_step 0.78, fringe_offset 1.80, drift 0.00, step -0.29, beam 0.00, faint -1.20
- gradual change 0.0000 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-23-008.png`

### practice-23-010 - test, wrong cause, mode G3

- gr, 80 kV, dose rate 601.761, received 6017.6, 16532 counts/px
- true: instrument (astigmatism, frame 2); program: beam (gradual change of the specimen), **sure**, decided by rung **beam**
- ratios: defect 0.30, fringe_step 0.00, fringe_offset 0.50, drift 0.03, step -0.29, beam 4.97, faint -26.55
- gradual change 0.2526 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-23-010.png`

### practice-23-018 - test, wrong cause, mode G2

- gr, 80 kV, dose rate 391.455, received 3914.5, 27578 counts/px
- true: instrument (astigmatism, frame 3); program: sample (nothing left to explain), **not sure**, decided by rung **none**
- ratios: defect 0.32, fringe_step 0.00, fringe_offset 0.56, drift 0.00, step -0.31, beam 0.00, faint -0.80
- gradual change 0.0000 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-23-018.png`

### practice-24-002 - test, wrong onset, mode D1

- bio, 300 kV, dose rate 0.245, received 2.5, 8806 counts/px
- true: instrument (defect, frame 1); program: instrument (detector defect, frame 0), **sure**, decided by rung **defect**
- ratios: defect 6.11, fringe_step 0.00, fringe_offset 0.00, drift 0.00, step -0.80, beam 0.00, faint -1.37
- gradual change 0.0000 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-24-002.png`

### practice-24-007 - test, wrong kind and onset, mode D2

- si, 200 kV, dose rate 32.421, received 324.2, 2100 counts/px
- true: instrument (drift, frame 1); program: instrument (detector defect, frame 3), **not sure**, decided by rung **defect**
- ratios: defect 1.23, fringe_step 0.43, fringe_offset 1.80, drift 0.00, step 0.36, beam 0.00, faint 1.04
- gradual change 0.0172 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-24-007.png`

### practice-24-019 - test, wrong cause, mode G3

- gr, 80 kV, dose rate 823.99, received 8239.9, 15136 counts/px
- true: instrument (astigmatism, frame 3); program: beam (gradual change of the specimen), **not sure**, decided by rung **beam**
- ratios: defect 0.33, fringe_step 0.00, fringe_offset 0.56, drift 0.00, step 0.49, beam 1.14, faint -1.21
- gradual change 0.0580 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-24-019.png`

### practice-24-025 - test, wrong onset, mode D1

- bio, 300 kV, dose rate 0.219, received 2.2, 6395 counts/px
- true: instrument (drift, frame 4); program: instrument (drift missing from the stage log, frame 2), **sure**, decided by rung **drift**
- ratios: defect 0.46, fringe_step 0.00, fringe_offset 0.00, drift 2.22, step 0.60, beam 0.02, faint 3.06
- gradual change 0.0009 (beam_change 0.0508); measurement broken: no
- figure: `results/errors_practice-24-025.png`

### practice-24-027 - test, wrong cause, mode G1

- gr, 80 kV, dose rate 111.648, received 1116.5, 27424 counts/px
- true: instrument (focus, frame 1); program: sample (nothing left to explain), **not sure**, decided by rung **none**
- ratios: defect 0.30, fringe_step 0.00, fringe_offset 0.95, drift 0.00, step -8.52, beam 0.00, faint -11804
- gradual change 0.0000 (beam_change 0.0508); measurement broken: yes
- figure: `results/errors_practice-24-027.png`
