# Two independent scorers: instrument fault yes/no, beam damage yes/no

Current method: evidence measured with `[filters] compare = "parametric"`, the rules defect, fringe_step, fringe_offset, drift, step (instrument) and beam. Each recording gets two answers. Instrument: does any instrument rule fire? Beam: does the beam rule (with the dose rule) fire? Same rules and ratios as `origin/model.py`, without "the first rule that fires decides". Thresholds start from the single model in config.toml and are tuned separately per scorer on the augmented copies of the tuning (600).

## Summary

Right answers, with config.toml thresholds / with thresholds tuned per scorer. Single label = the single model's own answer (config.toml); submitted = the submitted ensemble's answer.

| Set | Instrument yes/no | Beam yes/no | Combined label | Single label | Submitted |
|---|---|---|---|---|---|
| validation (120) | 113/120 / 113/120 | 106/120 / 105/120 | 100/120 / 98/120 | 113/120 | 113/120 |
| test (30) | 28/30 / 27/30 | 28/30 / 28/30 | 26/30 / 25/30 | 28/30 | 28/30 |
| mixed (augmented copies of seeds 21-24) | 283/337 / 284/337 | 282/337 / 281/337 | 235/337 / 234/337 | 271/337 | 271/337 |

"Single label" and "Submitted" are scored against the single label (on the mixed set they can never be right on a both-labels case). "Combined label" maps the two answers to sample / instrument / beam / both; on the clean sets the truth is a single cause, so 'both' counts as wrong there.

**Both-labels cases in the mixed set: 16. Both labels right: 4 (config.toml) / 5 (tuned).** With config.toml the instrument fault is found in 7 and the beam damage in 11.

Instrument recordings answered 'both' (config.toml), which the single-label program hides because the instrument rules come first: validation (120) 13, test (30) 2, mixed (augmented copies of seeds 21-24) 39. Combined label right, config.toml -> tuned: validation (120) 100 -> 98, test (30) 26 -> 25, mixed (augmented copies of seeds 21-24) 235 -> 234.

## Details

### Precision / recall (config.toml thresholds; tuned)

| Set | Instrument P / R | Beam P / R |
|---|---|---|
| validation (120) | 0.946 / 0.875; 0.923 / 0.9 | 0.708 / 1.0; 0.702 / 0.971 |
| test (30) | 1.0 / 0.8; 0.889 / 0.8 | 0.833 / 1.0; 0.833 / 1.0 |
| mixed (augmented copies of seeds 21-24) | 0.871 / 0.772; 0.862 / 0.791 | 0.656 / 0.872; 0.653 / 0.862 |

### Data

- **validation (120)**: 120 recordings, single-cause labels, never used for tuning
- **test (30)**: 30 recordings, single-cause labels (the labelled challenge recordings)
- **mixed (augmented copies of seeds 21-24)**: 337 recordings, 3 copies of each (copy 0 unchanged), outside-noise copies left out, 0 not measurable; truth counts {'sample': 101, 'instrument': 142, 'beam': 78, 'both': 16}

### Tuning

On 2754 augmented copies of seeds 1-20 (203 carry both faults; 0 kept copy could not be measured). Score: yes/no right for that scorer. OriginModel.tune from config.toml; each scorer moves only its own thresholds.

| Scorer | Right with config.toml | Right after tuning |
|---|---|---|
| instrument | 2271 | 2289 |
| beam | 2386 | 2389 |

Thresholds that changed (config.toml -> tuned):

- instrument: `decision.defect_sigmas` 25 -> 20.3063
- instrument: `decision.step_gap` 0.065 -> 0.0283
- instrument: `decision.step_t` 3 -> 1.3058
- instrument: `decision.fringe_offset` 3.4 -> 3.1723
- beam: `decision.beam_change` 0.125 -> 0.134
- beam: `dose.faint_change` 0.02 -> 0.0087

### Combined label, truth -> answer

- validation (120), config.toml: beam -> beam 34; instrument -> beam 1, both 13, instrument 22, sample 4; sample -> instrument 2, sample 44
- validation (120), tuned: beam -> beam 33, sample 1; instrument -> both 14, instrument 22, sample 4; sample -> instrument 3, sample 43
- test (30), config.toml: beam -> beam 10; instrument -> both 2, instrument 6, sample 2; sample -> sample 10
- test (30), tuned: beam -> beam 10; instrument -> both 2, instrument 6, sample 2; sample -> instrument 1, sample 9
- mixed (augmented copies of seeds 21-24), config.toml: beam -> beam 69, both 2, instrument 2, sample 5; both -> beam 7, both 4, instrument 3, sample 2; instrument -> beam 2, both 39, instrument 76, sample 25; sample -> beam 1, both 1, instrument 13, sample 86
- mixed (augmented copies of seeds 21-24), tuned: beam -> beam 68, both 2, instrument 2, sample 6; both -> beam 6, both 5, instrument 3, sample 2; instrument -> beam 1, both 40, instrument 77, sample 24; sample -> beam 1, both 1, instrument 15, sample 84

### Notes

- decide() rounds ratios to 2 decimals, so a ratio of 0.995-0.999 counts as fired. Recordings with a ratio within 0.005 of 1 (tuned): validation (120) 0, test (30) 0, mixed (augmented copies of seeds 21-24) 0.
- The mixed set is synthetic noise added after simulation (augment.py); its instrument noises are not the same faults TEM-view simulates. Guess: results on it say more about detecting added detector and blur noise than about real double faults.
- The clean sets have single-cause labels, so they cannot show whether a 'both' answer is right; only the mixed set can.
- Run record: version 0.2.0, inputs hashed in reports/two_scorers.json.
