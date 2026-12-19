# Live replay: real frames through the current measure code

The harness scores measure code on FakeInstrument scenes, which do not look like real frames (the 2026-12-17 scored
runs went 3/16). `scripts/replay_live.py` replays the frames recorded during those runs through the **current**
`measure.measure_feature` and scores the readings against the few labels we have. Use it for "before vs after" numbers
in a measure / acceptance PR, and as a regression check.

## The data

`runs/live-traces/live-2026-12-17/` (git-ignored, not in the repo; copied from the machine that ran the scored runs,
see its `dataset/BUILD.txt` and `last_sync.txt`). Layout:

| path | what |
|---|---|
| `runs/<run>/` | the 16 scored runs (agent mode). `trace.jsonl`, `frames/NNNNN.png` (8-bit, 512 px), `SUMMARY.txt` |
| `runs/<run>/frames_raw/NNNNN.png` | full-res uint16 1024x768 copies: only the 11 runs started at 14:44 or later |
| `sandbox_runs/`, `sandbox_runs_oldmain/` | 23 scripted sandbox runs (seed 1); `oldmain` = main @ 96322c8, 8-bit only |
| `dataset/manifest.csv` | one row per frame of the 32 runs in `runs/` + `sandbox_runs/` (paths relative to the teammate's root; the script maps them onto this layout) |
| `FINDINGS.md`, `server_status.json` | final status, score and submitted value per challenge |

In a trace, the agent's `measure_feature` call is an `agent.tool_call` event whose `why` holds the Measurement JSON,
**cut at 200 characters** (value, method and usually the good flag survive). Its frame is the last `instrument.acquire`
before it. `instrument.set` events give the control state (srot, tilt, mag...).

## Run it

```bash
uv run python scripts/replay_live.py --root runs/live-traces/live-2026-12-17 --stage-frames --out runs/replay-after
uv run python scripts/replay_live.py --compare runs/replay-before runs/replay-after    # writes runs/replay-after/compare.md
```

Frame selections (always use the same flags for before and after):

- default: the 68 frames the agent called `measure_feature` on (15 s on 12 cores);
- `--stage-frames`: plus the frames the scripted measure stage took (acquires between the previous stage result /
  tool call and a `measure.result`): 507 readings, about 90 s. This is the one to put in a PR: it adds the scored
  lens-diameter run and the seed-1 sandbox truths;
- `--all-frames`: every recorded frame (about 2000 readings, ~10 min: asic frames take up to 100 s each). A stress
  test of the acceptance rule on arbitrary views (overviews, focus ladders).

`--runs <substring>...` and `--challenges <id>...` narrow the set; `--workers 1` runs in-process. Exit code 2 if
`--root` does not exist. No network, no instrument.

What each frame gets:

- **frame**: `frames_raw/` if present (`raw16`); else the 8-bit copy, upsampled 2x bilinear back to 1024x768 and scaled
  to uint16 (`8bit-upsampled`). The code assumes a 1024-wide frame with `pixel = hfw / 1024`; upsampling keeps that
  pixel valid. The 8-bit copies were contrast-stretched and 2x2-binned, so their readings are approximate.
- **readout** (`ro`): `mag`, `hfw`, `pixel = 0.127 / mag / 1024`, `focus`, `stage{x, y, wd, tilt, rot}` from the acquire
  event and the replayed `set` events (start state: `docs/challenges.json` start.controls; set values clamped to the
  schema range like the server does, e.g. tilt 0.9 -> 0.785). Real readouts carry tilt under `stage`, not at the top
  level.
- **context**: the run's last `measure.result` before the frame as `{"value", "confidence", "debug": {}}` (debug is not
  in the trace), or None.

## Reading the summary

`summary.md` (also `summary.json`, and `results.jsonl` with one row per reading) has one row per run:

| column | meaning |
|---|---|
| n (tool) | readings (of which agent `measure_feature` frames) |
| raw16/8bit | frame kinds; 8-bit readings are approximate |
| good before | good=true in the trace (agent frames only: the scripted stage's frames have no recorded reading) |
| good now | good=true from the current code |
| FA | false accepts: good=true but outside tolerance of the truth, or within tolerance of a known-wrong submitted value |
| correct | good=true and within tolerance of the truth |
| missed | good=false but within tolerance of the truth |
| spread now | (max - min) / median of the good=true values: accepted readings that disagree are a failure even without a label |

A good change raises `correct` and lowers `FA`; `good now` alone means nothing. Then a per-challenge table and the
**reproduction check**: on agent frames the replayed value must match the recorded one (same frame, same code
generation). On the 2026-12-17 data with code e0dd340: 47/48 raw16 readings within 1 % (good flag 48/48), 10/19 8-bit
readings. If a later run of the same code stops reproducing, the replay is broken, not the code.

## Labels

| challenge | label | applies to | source |
|---|---|---|---|
| um-mems-pitch | truth ~ 1.4447e-5 m | scored run | scored correct (FINDINGS.md, server_status.json) |
| um-mems-gap | truth ~ 1.5416e-6 m | scored run | scored correct |
| um-lens-diameter | truth ~ 4.269275e-4 m | scored run | scored correct |
| um-mems-width, um-asic-pad, um-asic-m1..m4-width, um-pic-grating-duty, um-pic-spiral-pitch, um-pic-cladding, um-lens-pillar-diameter, um-tilt-height | truth NOT within tolerance of the submitted value | scored run | FINDINGS.md final table |
| um-mems-width 3.319e-6, um-mems-gap 1.675e-6, um-lens-pillar-diameter 2.366e-7, um-pic-grating-duty 0.549, um-pic-grating-pitch 0.928e-6 | truth (outer edge) | sandbox runs (seed 1) | `origin/harness/real-truth:docs/HARNESS_TRUTH.md` |
| um-pic-grating-pitch, um-lens-period (scored) | none: no submission (action budget) | | |

Tolerances: `microscopy.challenges.spec(id).tolerance`. A correct submission only says the truth is within tolerance of
it, so "correct" on scored runs is within tolerance of the submitted value, an approximation. The labels live in the
script (`SCORED_CORRECT`, `SCORED_WRONG`, `SANDBOX_TRUTH`).

## Limits

- Only `measure_feature` is replayed. The scripted `solve()` cannot be: it moves the stage, zooms and refocuses, and
  the recorded frames only cover the views it chose then.
- The first 5 scored runs (mems-width, grating-pitch, asic-pad, lens-period, mems-pitch) and all `oldmain` / early
  sandbox runs have 8-bit frames only. Fine periods suffer most (the grating-pitch tool frame does not survive the
  binning: 4.17e-7 recorded vs 1.56e-7 replayed).
- One run per scored challenge, few labels, and the positive labels are approximate. Small counts: a change of one or
  two readings is noise.
- The readout lacks what the trace did not log (probe current, frame time, brightness...); `measure_feature` does not
  read them today. A new code path that reads other readout fields will see them missing.
- `context.debug` is always `{}`.
