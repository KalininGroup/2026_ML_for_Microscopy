# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Hackathon repo: autonomous agent for a virtual SEM (Universal SEM Metrology competition). The goal is to measure 16 microscopy features (widths, pitches, diameters, etc.) from a virtual SEM by running a pipeline: **align → locate → measure**, then submitting exactly one answer per challenge.

Rules, scoring formula, API, and image geometry are all in `docs/COMPETITION.md` — read it before touching any submit or scoring logic.

## Hard rules

- **Never call `submit`, `start` on a scored challenge, or `give_up`** — each challenge has ONE attempt, no restart. Wrong answer = 0 points, same as no answer.
- All microscope access goes through `microscopy.instrument.Instrument` only. Never use the raw `semtwin` session directly.
- Never print or commit `.env` or API keys (`SEMTWIN_KEY`, `ANTHROPIC_API_KEY`).
- Do not tune on holdout seeds (`seed % 5 == 0`). The harness skips them unless `--include-holdout`.
- **Every change goes in a PR, never directly to `main`.** PR must include harness numbers before/after.
- Never make a change you cannot justify. If you cannot defend a design decision, it does not belong in the final product.

## Common commands

```bash
uv sync                                            # install / sync deps (fetches Python 3.12 if needed)
uv run pytest                                      # run all tests (skips live/llm by default)
uv run pytest tests/path/to/test_file.py::test_fn  # run a single test
uv run ruff check src tests scripts                # lint
uv run python -m microscopy.harness --module measure               # benchmark measure offline (fake scenes)
uv run python -m microscopy.harness --module measure --source fixtures  # benchmark on recorded sandbox data
uv run python -m microscopy.harness --module all --seeds 1 2 3     # full pipeline benchmark
uv run python -m microscopy.orchestrator --challenge um-asic-pad --source fake          # dry-run offline
uv run python -m microscopy.orchestrator --challenge um-asic-pad --seed 1               # dry-run, your sandbox
uv run streamlit run src/microscopy/dashboard/app.py               # live/replay dashboard
uv run python scripts/register.py --team boat-crew-2 --operator <name> --team-code cbI7Cg3--ZdegjVe
uv run python scripts/smoke.py                     # verify connection; writes runs/smoke.png and runs/schema.json
```

Scored runs require `--live --i-mean-it` **plus two y/N prompts**. Never run those without team agreement.

## Architecture

### Pipeline

Every challenge runs the same three-stage pipeline in `orchestrator`:

```
align.solve(inst, briefing)   →  Result(answer={})
locate.solve(inst, briefing)  →  Result(answer={"x": m, "y": m})
measure.solve(inst, briefing) →  Result(answer={"value": SI})  ← this is what gets submitted
```

The orchestrator (`src/microscopy/orchestrator/__init__.py`) runs the stages in order, enforces the `SUBMIT_DEADLINE_S` wall-clock cutoff, and is the **only place that calls `inst.submit()`**. Stage failures are caught and replaced with a zero-confidence Result so a broken stage never loses the run.

### Contracts (read `src/microscopy/types.py`)

- `Briefing` — parsed from the challenge JSON: `id`, `kind`, `brief`, `raw`.
- `Result` — what every `solve()` returns: `answer: dict`, `confidence: float` (0–1, calibrated), `why: str`, `debug: dict`.
- `TargetSpec` — extended spec for locate/measure; built from `challenges.spec_for(briefing)`. Has `quantity`, `feature`, `tolerance`, `hint`.

### Module boundaries

| Module | File(s) | Key public API |
|---|---|---|
| instrument | `instrument/client.py` | `connect()`, `Instrument.acquire()`, `.set()`, `.act()`, `.submit()`, `.ledger` |
| align | `align/` | `solve()`, `ensure_imaging()`, `autofocus()`, `align_column()` |
| locate | `locate/` | `solve()`, `find_candidates()`, `raster_search()` |
| **measure** | `measure/` | `solve()`, `measure_feature()`, `FOV_M` |
| orchestrator | `orchestrator/` | `run()`, `run_stages()`, `finalize()` |
| imaging | `imaging/` | `sharpness()`, `pixel_size()`, `px_to_m()`, `normalize()`, `denoise()`, `line_profile()` |
| harness | `harness/` | `python -m microscopy.harness` CLI |
| trace | `trace.py` | `trace.emit()`, `trace.result()`, `trace.run()` |

### Instrument layer

`Instrument` wraps the raw `semtwin` session with: rate limiting, a ledger (request/write/dose counts, touch-alarm guard), and automatic tracing. `FakeInstrument` (`instrument/fake.py`) is the offline equivalent with identical API — use it for all development. `FakeInstrument.for_challenge(id, seed)` creates a synthetic scene with exact ground truth. `connect(specimen, seed)` opens (or replaces) your live sandbox.

### Image geometry

`/image` is always `uint16 (768, 1024)` regardless of scan `res`. `hfw = 0.127 / mag`, `pixel = hfw / 1024`. At `srot=0`, `tilt=0`: `ΔstageX = −(u−512)·pixel`, `ΔstageY = −(v−384)·pixel`. Details: `docs/COMPETITION.md` § "Imaging geometry" and `src/microscopy/imaging/geometry.py`.

### Tracing

Every module emits events to `trace.py`. The dashboard reads **only** the trace. Call `trace.emit(module, action, params, confidence=, why=)` for key events; `trace.result(module, res)` at the end of `solve()`. Do not write to the trace from outside your module.

### Tunable numbers

All constants (confidence thresholds, deadlines, FOVs, seeds, model names) live in `src/microscopy/config.py`. Challenge specs and the 16 target briefs are in `src/microscopy/challenges.py` (backed by `docs/challenges.json`).

### Testing offline

Run with `FakeInstrument` or `--source fake` for zero-latency offline tests. Recorded sandbox data lives in `fixtures/` (`fixtures/mini/` is committed; full set via `scripts/fetch_fixtures.py`). Holdout seeds (`seed % 5 == 0`) are reserved for final evaluation — do not tune on them.

## Measure module (owner: Ahadu Mengesha)

Scope: `src/microscopy/measure/` only.

- `solve(inst, briefing) -> Result` — zooms to the per-challenge FOV in `FOV_M`, acquires a frame, calls `measure_feature`, returns `Result(answer={"value": SI})`.
- `measure_feature(img, ro, spec) -> Measurement` — one-frame measurement; also exposed as an agent tool. Keep this signature.
- Baseline score: **2288 / 16000**, pass rate **17 %** (fake, seeds 1–3).
- Quantities: `width`, `pitch`, `gap`, `height`, `diameter`, `duty` (dimensionless), `ratio` (dimensionless).
- Tolerance per challenge: 1–4 % relative (see `challenges.py`).
- Known weak spots: pitch challenges (needs FFT/autocorrelation), `um-tilt-height` (needs sidewall geometry), `pic-cladding` / `asic-m1/m2` (too few pixels at baseline FOV).
- Do not change `FOV_M` without measuring the effect in the harness first.

## Directory notes

- `runs/` — git-ignored; all images, logs, and harness output go here.
- `fixtures/` — recorded sandbox frames; `fixtures/mini/` committed, full set downloaded separately.
- `docs/` — `COMPETITION.md` (single source of truth for rules/API), `challenges.json` (offline snapshot of all 16 challenge definitions).
- `scripts/` — one-off utilities: `register.py`, `smoke.py`, `record.py`, `label.py`, `fetch_fixtures.py`.
- `src/microscopy/orchestrator/cassettes/` — recorded API cassettes for offline agent replay.
