# LithoGuard v2: Challenge 3.21 (TwinLitho)
Calibration-first, uncertainty-aware, autonomous inverse electron-beam lithography. **Research prototype; synthetic simulation only.** No physical exposure, microscope data or instrument control.

**Start here:** `LithoGuard_v2_Research_Summary.pdf` (2 pages) · `LithoGuard_Explorer_v2.html` (offline interactive dashboard) · `DEMO_SCRIPT_v2.txt` (2-minute voice-over) · `CHANGELOG.md` (audit, bug fixes, what changed).

## Headline (measured, `results_v2/summary_v2.json`)
| Scenario family (held-out layouts) | Organizer open-loop | LithoGuard v1 | LithoGuard v2 autonomous | Paired Δ vs v1 [95% CI] |
|---|---|---|---|---|
| v1 conditions (48) | 0.117 | 0.906 | 0.919 | +0.012 [-0.000, 0.036] |
| In-model random (36) | 0.285 | 0.931 | 0.946 | +0.016 [0.006, 0.027] |
| High noise (36) | 0.236 | 0.944 | 0.946 | +0.002 [-0.003, 0.008] (n.s.) |
| Out-of-model: sub-pixel drift, halo width (36) | 0.305 | 0.898 | 0.944 | +0.046 [0.025, 0.069] |
| Drifting beam (36) | 0.265 | 0.635 | 0.923 | +0.288 [0.215, 0.360] |

The gains come from calibration and drift forecasting; ensemble-robust planning did not help (see the summary, section 4). The v2 policy uses two diagnostic exposures where v1 uses one.

## Run (Python 3.11+; tested with 3.12.10, numpy 2.5.5, scipy 1.18.1 on Windows 11)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe test_v2.py                 # 13 v2 tests, incl. mocked Claude API loops (no spend)
.venv\Scripts\python.exe test_lithoguard.py; .venv\Scripts\python.exe test_calibration.py; .venv\Scripts\python.exe reproduce_with_official.py
.venv\Scripts\python.exe run_v2_benchmark.py        # ~5.5 min on 10 workers; --quick for a 1-min smoke test
.venv\Scripts\python.exe make_v2_outputs.py         # figures -> results_v2/figures
.venv\Scripts\python.exe make_summary_pdf.py        # RESEARCH_SUMMARY.md -> PDF
.venv\Scripts\python.exe make_dashboard_v2.py       # LithoGuard_Explorer_v2.html
.venv\Scripts\python.exe claude_agent_v2.py --seed 11 --output results_v2/agent_v2_offline_seed11.json   # offline, NOT Claude
```
Linux/macOS: use `.venv/bin/python`.

Optional live Claude run (billable; at most 12 calls, hard cap of 120k tokens, at claude-opus-5-5 list price ($4 / $20 per M tokens) the token cap bounds a run at about $2.40 in the worst case; typical runs should be far below that). Sign in with `ant auth login` or set `ANTHROPIC_API_KEY`; the script otherwise prompts for a key without echoing or saving it.
```
python claude_agent_v2.py --live --scenario drifting --seed 11 --output results_v2/agent_v2_live_seed11.json
```

## Live Claude v2 experiment (measured, verified)
`results_v2/agent_v2_live_seed11.json` records claude-opus-5-5 on the drifting-beam scenario, seed 11: 7 API calls, 18,901 input / 2,091 output tokens, about $0.12. Claude made two diagnostics, detected drift of (0.757, 0.740) px/step (z ≈ 10.5), chose an extrapolated plan over a calibrated one whose prediction ignored drift, and measured a **simulated IoU of 0.948** in its only trial.
- `agent_v2_live_seed11_verification.txt`: a deterministic replay reproduced 10/10 tool results exactly, plus evaluator-side checks. The rejected plan would have scored 0.687 (counterfactual; it was not a trial).
- This is a single run in a synthetic twin. It is not benchmark evidence and not physical validation.

## v2 files
- `calibration_v2.py`: closed-form gain/halo-fraction calibration, sub-pixel drift twin (`SubpixelTwin`), model-free noise estimate, bootstrap posterior, D-optimal coupon scoring, risk maps, expected IoU.
- `autonomy.py`: autonomous two-diagnostic policy (coupon choice, drift-change test, forecasting, decision-theoretic plan selection).
- `scenarios_v2.py`: predeclared scenario families and the out-of-model / drifting truth simulators.
- `run_v2_benchmark.py`: parallel, seeded benchmark with cluster-bootstrap CIs, paired Wilcoxon tests, ablations and uncertainty metrics.
- `claude_agent_v2.py`: Claude-directed time-stepped experiment (diagnose / forecast / plan / trial / status).
- `results_v2/`: per-case CSVs, summary JSON, policy logs, examples, environment, the v1 reproduction check, and agent runs.
- `lithoguard.py`: v1 planner; now accepts an explicit scenario ensemble (`models=`), with output bit-identical to v1 otherwise (tested).

The original v1 project is preserved unchanged in `../LithoGuard_v1_original_backup/`. The v1 documentation follows.

---

# LithoGuard — Challenge 3.21
Physics-informed threshold-aware robust inverse lithography. Research prototype, synthetic simulation only.

## Run (Python 3.11+)
From this folder:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe test_lithoguard.py
.venv\Scripts\python.exe reproduce_with_official.py
.venv\Scripts\python.exe run_benchmark.py
.venv\Scripts\python.exe virtual_demo.py
```
Linux/macOS: replace the executable path with .venv/bin/python. No Claude API key needed.

## Files
- lithoguard.py: new nominal and robust planners.
- twinlitho.py: original MIT simulator by Dr. Kenan Elibol, retrieved from official repository.
- benchmark_model.py: independently reconstructed subset used for comparison.
- run_benchmark.py: official geometry splits and four original baselines, plus 70-step physics baseline and two LithoGuard variants.
- test_lithoguard.py / reproduce_with_official.py: basic unit tests and cross-check.
- virtual_demo.py: illustrative normalized virtual drive simulation (not physical instructions).
- results/: full per-case metrics, aggregates, example and failure arrays, scan and visual plots.

## Scope and fairness
The evaluator's true shifted condition is kept out of the dose planner, but the official benchmark definition is public. Results are synthetic, not blinded competition scores. Robustness scenarios are symmetric and predeclared; no neural network is claimed. The planner is slower and spends more dose, and the robust variant sacrifices nominal fidelity. The 70-step baseline is a step-count control, not a compute-matched comparison. Virtual dwell ticks are dimensionless and not the organizer's separate calibrated v2 digital-twin execution engine. Physical use is not supported. No claim of winning or actual fabrication.

Upstream: https://github.com/KenanElibol/TwinLitho — commit 4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f. Original LICENSE retained. AI-assisted implementation; participants must review, validate, disclose assistance appropriately and confirm eligibility before submitting.

To regenerate plots, PDF and video storyboard, run `python make_outputs.py` after the benchmark and virtual demo.

## Adaptive upgrade — calibration before re-planning
Run `python test_calibration.py` and `python run_calibration.py`, then `python make_adaptive_outputs.py`.
A separate asymmetric diagnostic exposure is simulated and corrupted with seeded Gaussian noise. `calibration.py` estimates integer drift, gain and core width without receiving the true process or test layout. The adaptive planner uses the estimated twin. It requires a continuous exposure proxy, not merely a binary developed image; no physical measurements or instrument control are claimed. Four process cases, 12 repeated held-out geometries per case, and five methods include a calibrated conventional-physics control. The risk map is empirical scenario disagreement, not calibrated probability. Exact original baseline results remain under results/benchmark.csv. AI assistance was used for implementation and documentation.

For an offline evidence browser, open `Experiment_Explorer.html` in any browser; regenerate after the adaptive outputs with `python make_dashboard.py`.
