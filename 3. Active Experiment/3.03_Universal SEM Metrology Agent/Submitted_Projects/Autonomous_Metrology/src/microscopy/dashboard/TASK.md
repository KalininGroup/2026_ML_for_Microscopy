# dashboard + presentation

Owner: Angelina Ju

## Goal
Judges and the team watch the agent work: current image, controls, time/writes/dose, each module's
why + confidence, the agent's reasoning and the human approval. Also the final presentation.

## Interface
Reads ONLY `trace.jsonl` files (schema: `src/microscopy/trace.py`, fields v, run_id, seq, ts, t, module,
action, params, image, dose_C, confidence, why, ledger). Frames are PNGs next to the trace.

Experimenter front end (no terminal needed):
- **Run panel** (sidebar): challenge, seed, source (fake | sandbox), mode (scripted | agent) -> starts
  `python -m microscopy.orchestrator ...` as a subprocess (`data.orchestrator_cmd`). Always a dry run: the
  scored-run flags are refused in code and tested. Run is disabled while your run, or any sandbox run started
  from this dashboard, is going (one sandbox per person). stdout/stderr go to `runs/.dashboard/`.
- The view switches to the new trace with Live on; a status box shows running / done / the stderr tail.
- Top of the Run view: briefing card (`challenges.spec`), stage bar align -> locate -> measure -> submit,
  answer in nm / µm (dimensionless for duty, ratio), confidence, error vs truth, 540 s clock, confidence
  timeline (`data.timeline`).
- **History** view: one row per orchestrator run in `runs/` (`data.history`); click a row to replay it.
  Seed / source / mode are not in the trace, so the dashboard writes `launch.json` next to runs it starts.
- Error vs truth needs the truth in the trace as `params.truth = {"value": SI}` (`data.truth_of`); the
  orchestrator does not emit it yet.

For non-computational scientists (plain words first, code details last):
- **Learn** view: how a run works, the steps of every run (`data.STAGE_INFO`) and a glossary (`data.GLOSSARY`), which
  also feeds the tooltips on every control and number.
- Run view: one headline number, the **Answer**, with confidence, error and time in sentences under it;
  "Microscope image" (frame with a scale bar from the logged magnification,
  `data.field_of_view` / `data.scale_bar`, and field of view / magnification / focus in the caption) and
  "Steps so far" (`data.activity`: each module message once, in words). Raw events, settings and
  per-module judgements are in a collapsed "Technical details" section.
- **Test on 4 samples**: the same challenge on the next 4 non-holdout seeds (`data.test_seeds`), one run after another.
  Each seed is a different sample with a different true size, so History reports each answer's error against
  its own true value: bias (mean error), ±2σ of the errors, and how many are within tolerance
  (`data.batch_summary`). Without the truth in the trace it says the answers can't be checked yet.
```
uv run streamlit run src/microscopy/dashboard/app.py       # replay or live-follow runs/**/trace.jsonl
uv run python scripts/make_example_trace.py [--agent]       # regenerate the shipped example
```
`data.py` = pure trace -> state (tested). `app.py` = Streamlit UI. `DESIGN.md` = the visual rules and why
(one accent `data.ACCENT`, step colours `data.STEP_STYLE`, copy rules); theme in `.streamlit/config.toml`.

## May call
`microscopy.trace`, `microscopy.config`. No microscope, no API key.

## Metric
Can a judge understand in 10 s what the agent is doing and why? Live view refresh <= 1 s.

## Baseline
Working replay + live follow with metrics row, image, module why/confidence bars, controls, event table.
Now: Run button, briefing / stage / answer / clock / confidence timeline, History.

## Ideas
Timeline of confidence per module, score-vs-time curve (`scoring.py`), image overlay of candidates and
measured edges (emit them in trace params), agent message stream, slides from a recorded run.

## Rules that apply to everyone
- Microscope access only through `microscopy.instrument.Instrument`. Units SI.
- Never `submit`, `start` a scored challenge or `give_up`. Sandbox only. 1 sandbox per person: `connect()` closes your old one, so never run two things against the live API at once.
- Never print or commit `.env` / keys.
- Don't tune on holdout seeds (seed % 5 == 0). The harness skips them unless `--include-holdout`.
- PR = harness numbers before/after (template asks for them). `uv run pytest` and `uv run ruff check` green.

## Papers/notes
