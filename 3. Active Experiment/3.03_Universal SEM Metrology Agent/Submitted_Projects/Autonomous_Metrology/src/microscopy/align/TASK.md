# align: startup, column alignment, focus

Owner: Langa Lunga (also owns locate)

Do align first: locate and measure call `autofocus`, and every benchmark downstream depends on a sharp image.

## Goal
From the challenge start state (gun ~4 % transmission, aperture wobble ~11 px, stig off, defocused,
tilt/rotation set) get a sharp, stigmated, well-exposed image as fast as possible.
**The sandbox autos (autoFocus, autoStig, autoSource, ...) are LOCKED in scored runs.** The harness blocks
them while your code runs.

## Interface
```python
from microscopy import align
align.solve(inst, briefing) -> Result(answer={}, confidence, why)   # whole stage
align.ensure_imaging(inst) -> None        # pump + beam on   (locate/measure call this)
align.autofocus(inst, span=1e-3, steps=9, refine=1) -> float   # sharpness  (locate/measure call this)
align.align_column(inst) -> dict          # gun / aperture / stig centre; returns panel meters
```
Keep `ensure_imaging` and `autofocus` signatures stable: other modules and the agent's tools call them.

## May call
`Instrument`, `microscopy.imaging` (sharpness metrics, preprocessing), `instrument.panel.parse_panel`
(gun_pct, wobble_px, stig_shift_px meters).

## Metric
`uv run python -m microscopy.harness --module align` (add `--source fixtures` / `--source live --seeds 1`)
- focus_err_m, stig_err (vs truth), final_sharpness, gun_pct (target 100), wobble_px (target 0)
- est_live_s, writes, dose_C, touch_alarms (each alarm = -50 points)

## Baseline (fake, seeds 1-3, 48 cases)
| focus_err_m | stig_err | sharpness | gun_pct | wobble_px | est_live_s | writes |
|---|---|---|---|---|---|---|
| 4.8e-4 | 0.29 | 0.16 | 4.7 | 10 | 10.5 | 20 |
`align_column` is a stub (gun and aperture not touched); the focus sweep is coarse.

## Ideas
Gun tilt/shift maximise transmission (gun meter); aperture wobble minimisation; stig via image FFT
anisotropy or the stig-shift meter; focus via golden-section search on a fast low-res scan.

## Rules that apply to everyone
- Microscope access only through `microscopy.instrument.Instrument`. Units SI.
- Never `submit`, `start` a scored challenge or `give_up`. Sandbox only. 1 sandbox per person: `connect()` closes your old one, so never run two things against the live API at once.
- Never print or commit `.env` / keys.
- Don't tune on holdout seeds (seed % 5 == 0). The harness skips them unless `--include-holdout`.
- PR = harness numbers before/after (template asks for them). `uv run pytest` and `uv run ruff check` green.

## Papers/notes
