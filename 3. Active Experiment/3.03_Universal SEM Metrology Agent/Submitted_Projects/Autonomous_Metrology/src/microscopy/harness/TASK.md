# harness: benchmarks that decide what we ship

Owner: Varrun Prakash (has an API key)

## Goal
Everyone's PR is judged by harness numbers. Make them trustworthy (truth), cheap (offline) and fair
(holdout seeds, realistic timing).

## Interface
```
uv run python -m microscopy.harness --module {align,locate,measure,all} --source {fake,fixtures,live}
    [--specimens ...] [--seeds ...] [--challenges ...] [--mode agent] [--include-holdout] [--images]
-> runs/harness-*/results.jsonl, summary.json, summary.md, cases/<case>/<module>/trace.jsonl
```
Files: `cases.py` (holdout), `truth.py` (truth per source, oracles that isolate modules), `metrics.py`
(per-module metrics, calibration, expected score), `runner.py`, `__main__.py`. Scoring: `microscopy/scoring.py`.

## May call
Everything (it is the test bench). Your key is for `--source live` runs, timing calibration and recording
fixtures: your own sandbox only, sequentially (connect() closes your previous sandbox).

## Metric
How well harness predictions match reality: est_live_s vs real wall time (`--source live`), fake vs fixtures vs live gaps.

## Baseline (fake, seeds 1-3)
See the module TASK.md files. A 48-case module run takes about 1 min offline.

## Open items
- Fixture truth (labels.json) comes from Chloe (fixtures/README.md); it is loaded automatically, so locate/measure
  get fixture numbers as soon as labels exist. Report how many cases have labels.
- Record more fixture seeds with your key: `scripts/record.py --seeds 2 3 4`.
- `LIVE_S_PER_REQUEST` measured once (1.5 s, see config.py): re-measure on more cases; add LLM latency for agent mode.
- A `--compare runs/A runs/B` diff table for PRs. Parallel offline runs (multiprocessing).

## Rules that apply to everyone
- Microscope access only through `microscopy.instrument.Instrument`. Units SI.
- Never `submit`, `start` a scored challenge or `give_up`. Sandbox only. 1 sandbox per person: `connect()` closes your old one, so never run two things against the live API at once.
- Never print or commit `.env` / keys.
- Don't tune on holdout seeds (seed % 5 == 0). The harness skips them unless `--include-holdout`.
- PR = harness numbers before/after (template asks for them). `uv run pytest` and `uv run ruff check` green.

## Papers/notes
