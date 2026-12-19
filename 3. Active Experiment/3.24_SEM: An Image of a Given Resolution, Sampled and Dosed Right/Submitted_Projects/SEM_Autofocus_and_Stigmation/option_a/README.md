# Option A: the same analytical core on the EDMORE twin server

*Added after the submission, before the hackathon deadline. The submitted solver, its results, the report and the video are unchanged; they use the in-process harness (option B). This folder shows that the method also runs on the challenge's default backend, the EDMORE twin server (option A).*

## Result

The same analytical core carried over to the EDMORE twin server: known working-distance perturbations, a physical probe model fitted to image spectra, a correction, then a Rose-criterion exposure. No training and no learned model. The main changes: a Gaussian instead of a disc probe model, two standard column alignments measured from image shifts, and a table of the convergence angle against probe current (all listed below).

Held-out practice seeds 700-999 (and 680-689 for the single-server check), never used during development, scored by the official `mlm3.sem.score.score_s1`:

| Part | Seeds | Runs passed | Mean score | Mean time | Worst d50/target | Lowest CNR |
|:--|:--|--:|--:|--:|--:|--:|
| Fresh state per run | 700-999 | **900/900** | **0.960** | 2.52 s | 0.66 | 7.8 |
| Same seeds again (the server is not deterministic) | 700-799 | 300/300 | 0.960 | 2.51 s | 0.50 | 8.6 |
| Server state left by the previous run (no reset by the test harness; the solver zeroes stigmator and alignments at start) | 900-999 | 300/300 | 0.960 | 2.53 s | 0.62 | 8.0 |
| One server at a time (no parallel load) | 680-689 | 30/30 | 0.961 | 2.42 s | 0.39 | 8.9 |

Per task (fresh state, 300 runs each): S1-a 0.963 (2.32 s), S1-b 0.968 (2.00 s), S1-c 0.949 (3.24 s). With 0 failures in 900 runs, the 95 % upper bound of the failure rate is about 0.3 %.

Per-run data: [results/heldout_option_a.csv](results/heldout_option_a.csv). Recompute the table with `python option_a/results/summary.py`.

**These scores are not comparable to the 0.98 of the submission.** Option A charges the frame times the server reports plus the real compute time of the client; option B charges a fixed cost per action.

## What differs on the twin server, and what we changed

| Twin server behavior | Change (all in [sem_s1/](sem_s1/) of this folder) |
|:--|:--|
| Blurs with a Gaussian probe, σ = 0.5·α·\|z ± A\| | Focus and astigmatism from log power ratios of frames at known WD offsets. The unknown specimen spectrum cancels in the ratio, and the ratio is linear in defocus and the two astigmatism components, so a robust least-squares fit solves it ([focus_a.py](sem_s1/focus_a.py)). |
| Convergence angle α depends on the probe current | α from a table α(current), measured from through-focus images on an aligned column ([calibrate_edmore.py](sem_s1/calibrate_edmore.py)). The controller reads only the probe current. |
| Objective aperture and stigmator center are misaligned | Both aligned from image shifts: the aperture from the coarse focus pair, the stigmator center from one frame after the stigmator move ([align.py](sem_s1/align.py)). |
| Stigmator and alignments carry over between sessions | Every solve starts from a zero stigmator and zero alignments and measures the column as it is. |
| Focus frames are charged at their nominal frame time | Focus frames at scan rate 2 (83 ms per 512 × 384 frame) instead of 4 (225 ms). |
| `Set` answers `(code, value)`; probe current at most 11.36 nA | The scope wrapper accepts the tuple. The profile stays within the real-tool currents (8.67 nA at 15 kV, 5.06 nA at 5 kV). |

All settings are in one profile, [gemini500_edmore.yaml](sem_s1/config/gemini500_edmore.yaml), which extends the submitted profile B. The full code difference to the submitted `sem_s1/` is [changes_vs_submitted.diff](changes_vs_submitted.diff) (7 files: 4 new, 3 changed). With the submitted profiles the changed files behave as before.

## How the settings were chosen

- Alignment constants: twin seeds 7 and 8. α table: seeds 0-3. Start-of-run reset and scan rate: seeds 0-39 (rates 1-4 compared; rate 1 was 0.005 better but left less resolution margin, so we kept rate 2).
- Development comparisons ran on seeds 100-329 and an earlier version on 330-679.
- Seeds 700-999 were used only for the final test above. The server accepts practice seeds below 1000 only, so the carried-over test reuses seeds 900-999 under different conditions.

## Run it

Needs the full EDMORE repository (the [EDMORE/](../EDMORE/) folder in this repository holds only what the harness needs, not the server) and the environment of the main [README](../README.md#test-it-yourself):

```sh
git clone https://github.com/ben-mengz/EDMORE runs/EDMORE
git -C runs/EDMORE checkout 2a342b2
python option_a/bench/run.py --seeds 700-702 --ports 8700-8702 --out runs/option_a/test.jsonl
python option_a/bench/run.py --seeds 900-902 --ports 8700-8702 --out runs/option_a/test_noreset.jsonl --no-reset
```

[bench/run.py](bench/run.py) starts one twin server per port, runs the solver from this folder in one worker per server, scores each run with `mlm3.sem.score.score_s1` from [MLM3_Challenges/](../MLM3_Challenges/), and writes one JSON line per run. Expected: every run passes, with scores near 0.96. Exact values vary, because the server is not deterministic and its time includes the client's compute time. Measured: one seed with three tasks in about 25 s on one server.

Unit test of the Gaussian focus fit: `PYTHONPATH=option_a:MLM3_Challenges python option_a/tests/test_focus_a.py`.

## Limits

- **Simulated only.** Nothing was tested on a real microscope.
- **Same model family.** The fit assumes the Gaussian probe the twin uses, so these numbers do not measure robustness to a different probe shape.
- **Built after the video.** The submitted solver alone does not run on option A; this folder is a separate copy with the changes above.
- **Small calibration base.** Alignment constants come from 2 seeds and the α table from 4 seeds. They held on 1,530 test runs (1,230 distinct seed and task states), but they are not a broad calibration.
- **Zeroing at start discards a good previous alignment.** A real operator would keep it; here it costs nothing because the alignments are re-measured in every run.
- **Time depends on the computer.** Scores were measured on one Linux workstation with 10 servers in parallel; the single-server run gives about the same scores.
