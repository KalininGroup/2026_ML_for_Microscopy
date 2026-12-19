# A survey-then-zoom agent for CNT diameter distributions on a simulated TEM

**ML for Microscopy Hackathon 3, challenge 3.6 (autonomous TEM).** An agent drives the `temtwin` digital-twin TEM
([cab-ucf/tem_sim](https://github.com/cab-ucf/tem_sim)) to estimate each carbon-nanotube sample's outer-diameter
distribution using as little *instrument* time (`scope.t`) as possible. Accuracy is the per-sample 1-Wasserstein
distance (nm) from the official `score.py` ([cab-ucf/tem_cnt_data](https://github.com/cab-ucf/tem_cnt_data)).

Write-up (2 pages): [`docs/writeup.pdf`](docs/writeup.pdf). Video pitch (about 2.5 min): <https://youtu.be/4ffwvHrrjcQ>.

## Result (eval, 25 samples, one run, nothing tuned on eval)

| Budget (s) | 0 (prior only) | 15 | 30 | 60 | 120 | 300 |
|---|---:|---:|---:|---:|---:|---:|
| Eval mean W1 (nm) | 0.543 | 0.480 | 0.475 | 0.502 | **0.426** | **0.427** |
| Eval median W1 (nm) | 0.311 | 0.333 | 0.381 | 0.343 | 0.329 | 0.293 |
| Train mean W1 (nm), 33 samples | 0.690 | 0.548 | 0.491 | 0.485 | 0.461 | 0.440 |

![W1 vs instrument time](docs/figures/fig1_w1_vs_time.png)

Mean error falls 22 % within 120 s of instrument time. The gain is uneven: it comes mostly from samples where the
reactor log mis-predicts the spread or tube kinds (S15, S9, S24). Of the 18 imaged eval samples, 9 improve, 6 get
worse (worst: S7) and 3 change by less than 0.02 nm; the 7 thin-SWCNT samples keep the prior by design. Details and failure cases: `docs/writeup.pdf`.

## Method

1. **Reactor-log prior (0 s):** main diameter mode = 0.850 x catalyst (fitted on train), log-normal, shared spread;
   catalysts < 2.2 nm give SWCNTs plus a DWCNT kind at 1.35x. (`agent/prior.py`, `agent/prior_params.json`)
2. **Survey:** stage move to the next field of a spiral (1 s), one 0.1 s frame at 4 nm/px; find tube segments and
   reject carbon-film hole edges (`agent/find.py`); link segments into strands.
3. **Zoom:** image+beam shift (<= 2 um) onto each new strand, one 0.2 s frame at 0.4 nm/px (0.2 nm/px for tubes under
   6 px), measure outer diameters wall to wall (`agent/measure.py`, `agent/postprocess.py`); drop repeats of the
   same tube (diameter within 1.2 % and position within 1.5 um).
4. **Estimate after every field:** prior-anchored log-normal mixture (`agent/estimate2.py`).

Entry point: `agent/agent.py`, `run(scope, line1, budget_s)` is a generator yielding `(t, quantiles)`, where
`line1` is the first line (reactor log) of the sample file.

## Fair-play rules we imposed

- Camera fixed at 512 x 512 (a bigger camera costs no time in the simulator).
- Image/beam shift capped at +-2 um; the stage (1 s per move) for anything farther.
- The agent reads only line 1 of a sample file and never calls the simulator's ground truth (`truth.*`). Truth is
  used only in `dev/` scripts (marked DEV ONLY) and by the harness for scoring.

## Reproduce

Windows (PowerShell; uses the prebuilt simulator wheel in `wheels/`, no Rust needed):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1 -Quick   # setup check: 2 samples, 0 and 15 s, ~1-2 min
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1          # full eval run, all budgets
```

Linux/macOS (builds the simulator from source; needs a [Rust toolchain](https://rustup.rs); this script was not tested by us):

```bash
bash scripts/reproduce.sh --quick
bash scripts/reproduce.sh
```

The scripts fetch `tem_cnt_data` (and, on Linux, `tem_sim`) at the pinned commits, create `.venv`, run a smoke test
(expect `8.00 nm/px` and `0.167 nm/px`) and run `agent/evaluate.py`. Outputs go to `results/quick/` or `results/eval/`:
one estimate file per budget (`mine_eval_b<budget>.npz`, the format `score.py` reads), official scores, a summary CSV
and the W1-vs-time plot. To run the encrypted test split once decrypted, put it at `third_party/tem_cnt_data/test/`
and pass `--folder test`.

Note: `-Quick` will not match `results/submitted/` exactly, for two reasons: `score.py` draws its reference
distribution with one random generator across all scored samples, so scoring a subset shifts per-sample values; and
the agent is told the largest budget (15 s instead of 300 s), which changes its last steps. In our test both
together moved per-sample W1 by about 0.01 nm (S9 at 15 s: 0.831 vs 0.841 nm).

## What is in the repo

| Path | Contents |
|---|---|
| `agent/` | the agent and its modules, the evaluation harness `evaluate.py`, a smoke test, two baseline agents (`agents/prior_agent.py`, `agents/random_agent.py`) |
| `results/submitted/` | our runs: `eval_v2/`, `train_v2/` (estimates per budget, scores, logs, plots) and `mine_prior_eval.npz` (prior-only) |
| `dev/` | development scripts that use ground truth (offline estimator tuning `replay.py`, diagnostics, `FINDINGS.md`) |
| `docs/` | write-up PDF and figures |
| `wheels/` | Windows wheel of `temtwin` built by us from `cab-ucf/tem_sim` at commit `34e57ab` |

## Attribution and disclosure

- Simulator: [cab-ucf/tem_sim](https://github.com/cab-ucf/tem_sim) (GPL-3.0), commit `34e57ab`. The wheel in
  `wheels/` is an unmodified build of it; its source is available at that commit.
- Data and scorer: [cab-ucf/tem_cnt_data](https://github.com/cab-ucf/tem_cnt_data) (GPL-3.0), commit `712f1dd`.
- Libraries: NumPy, SciPy, scikit-image, Matplotlib. No pretrained models or outside data.
- This repository is GPL-3.0 (see `LICENSE`).
- All work was done during the hackathon (15-17 Dec 2026).

## Limitations

- Thin SWCNTs: low contrast at survey resolution and bundles measured as one tube, so the prior is kept for them.
- One run with one seed; run-to-run variation was not measured.
- The challenge scorer ignores time; we report W1 at fixed instrument-time budgets.
