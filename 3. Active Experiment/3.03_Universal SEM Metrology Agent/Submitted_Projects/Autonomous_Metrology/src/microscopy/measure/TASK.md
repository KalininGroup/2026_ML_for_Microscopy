# measure: one number in SI units

Owner: Ahadu Mengesha

## Goal
With the target centred, return the value the challenge asks for (width, pitch, gap, diameter, duty, height,
ratio) within the tolerance (1-4 %, see `challenges.py`). Wrong = 0 points, same as no answer.

## Interface
```python
from microscopy import measure
measure.solve(inst, briefing) -> Result(answer={"value": float}, confidence, why)
measure.measure_feature(img, ro, spec) -> Measurement(value, n, spread, ...)   # agent tool too
measure.FOV_M[challenge_id]            # field of view used per challenge
```
`Result.confidence` should be calibrated: P(within tolerance). The harness reports a calibration table.

## May call
`Instrument`, `align.autofocus`, `microscopy.imaging` (px_to_m, profiles, preprocessing), `microscopy.challenges`.

## Metric
`uv run python -m microscopy.harness --module measure` (target centred by the harness):
abs_rel_err, pass rate, expected total score (/16000), calibration (Brier), est_live_s.

## Baseline (fake, seeds 1-3, 48 cases) - expected score 2288 / 16000, pass rate 17 %
Passing: asic-pad, lens-diameter, mems-pitch (2/3). Worst: tilt-height (needs tilt geometry),
pic-cladding, asic-m1/m2 (too few pixels per line at the baseline FOV), grating/spiral/lens pitch
(pitch from run lengths is wrong: use FFT/autocorrelation).

## Ideas
Sub-pixel edge fitting (erf fit on averaged profiles), FFT pitch, more pixels per feature (mag / res
choice per challenge), several frames and median, tilt correction 1/sin or 1/cos for heights.

## Rules that apply to everyone
- Microscope access only through `microscopy.instrument.Instrument`. Units SI.
- Never `submit`, `start` a scored challenge or `give_up`. Sandbox only. 1 sandbox per person: `connect()` closes your old one, so never run two things against the live API at once.
- Never print or commit `.env` / keys.
- Don't tune on holdout seeds (seed % 5 == 0). The harness skips them unless `--include-holdout`.
- PR = harness numbers before/after (template asks for them). `uv run pytest` and `uv run ruff check` green.

## Papers/notes
