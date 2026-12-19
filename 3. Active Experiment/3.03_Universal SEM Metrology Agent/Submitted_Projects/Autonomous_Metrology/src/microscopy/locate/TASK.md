# locate: find the target and centre it

Owner: Langa Lunga (also owns align)

## Goal
Given the briefing (which feature, e.g. "M4 metal line", "bond pad", "lens pillar"), move the stage so the
target is centred in view, fast. Stage range is about +/-0.6 mm; the start view is not on target.

## Interface
```python
from microscopy import locate
locate.solve(inst, briefing) -> Result(answer={"x": m, "y": m}, confidence, why)   # stage left centred on target
locate.find_candidates(img, ro, spec, k=5) -> list[Candidate]   # pixel + stage x, y, score (agent tool too)
locate.raster_search(inst, spec, mag=300, grid=(3, 4))          # baseline search
```
`spec = challenges.spec_for(briefing)` gives quantity/feature/hint. Pixel->stage maths: `microscopy.imaging.geometry`.

## May call
`Instrument`, `align.ensure_imaging`, `align.autofocus`, `microscopy.imaging`, `microscopy.challenges`.

## Metric
`uv run python -m microscopy.harness --module locate` (column is pre-aligned by the harness, so you are
measured alone): pos_err_m vs the true target, est_live_s, writes, dose_C.
`--source fixtures` needs labels: `scripts/label.py fixtures/asic/1 um-asic-m4-width`.

## Baseline (fake, seeds 1-3, 48 cases)
| pos_err_m | est_live_s | writes |
|---|---|---|
| 5.5e-4 | 6.5 | 14 |
Raster + "most structure" picks essentially a random place.

## Ideas
Low-mag overview mosaic, then template / feature matching per challenge type; use what the specimen
looks like at low mag (recorded L0 layers in fixtures); ask Claude to pick among candidates from a thumbnail.

## Rules that apply to everyone
- Microscope access only through `microscopy.instrument.Instrument`. Units SI.
- Never `submit`, `start` a scored challenge or `give_up`. Sandbox only. 1 sandbox per person: `connect()` closes your old one, so never run two things against the live API at once.
- Never print or commit `.env` / keys.
- Don't tune on holdout seeds (seed % 5 == 0). The harness skips them unless `--include-holdout`.
- PR = harness numbers before/after (template asks for them). `uv run pytest` and `uv run ruff check` green.

## Papers/notes
