# Execution times of the LSTM tests (challenge 2.11)

Date of record: December 17, 2026.
Source: `outputs/lstm/` of the main repo (sweep logs, checkpoint timestamps, summaries).
Output copies: `/outputs/` at the repo root is gitignored, so the runs do not live in the repo. Copies of every file cited by this doc are stored under `tested_models/lstm/outputs/lstm/`, mirroring the original `outputs/lstm/` layout one-to-one. Every `outputs/lstm/...` reference below means that copy.
Actual sweep hardware: 2x NVIDIA GeForce RTX 3060 (12288 MiB each), driver 620.70.10.
Note: the LSTM backlog (Dec 15, in git history, commit f6663ac) describes an RTX 3050 Ti with 4 GB; the GPU sweeps ran on a different machine with 2x RTX 3060 12 GB. Cite the correct hardware in the report.

## 1. Recorded times per run

The script `scripts/lstm/sweep.py` only records total wall-clock time (`done in Xs` at the end). There are no per-job or per-epoch timings in the results; what follows combines the "done" lines from the logs with checkpoint timestamps.

| Run | Date and time | Duration | Run configuration | Status |
|---|---|---|---|---|
| Phase 1-2 (`experiments.csv`) | Dec 15, 18:10-18:34 | ~24 min as a block (no individual record) | LOOV over 3 bond movies, window=32, hidden=64, bidir; 6 runs (heuristic, logistic, lstm/gru x k/delta_k) | Completed |
| `sweep_smoke_gpu` | Dec 15, 22:26 | **34 s** (log) | 4 configs x 1 fold, epochs 1-3, 10,000 samples, 4 workers, 2 GPUs | Completed; best c000 (hidden 256, window 32, 2 layers) @ epoch 6: exact 0.439, mae 0.649 |
| `sweep_gpu` | Dec 15, ~22:30-22:36 | ~6-7 min (no "done" line) | 32 configs x 3 folds = 96 jobs, epochs 1-10, 37,500 samples, 8 workers, 2 GPUs | **Crashed**: uncaught `OutOfMemoryError`; died in round 0 with 45 checkpoints and no summaries |
| `sweep_smoke_cuda` | Dec 15, 22:51 | ~13 s (estimated from checkpoints; no log) | 4 configs, best @ epoch 6 with 2 folds | Results on disk; best c001 (hidden 32, window 32, 2 layers): exact 0.459, mae 0.605 |
| `sweep_gpu_center` | Dec 15, 22:53 -> Dec 16, 00:01 | **4098 s (~68 min)** (log) | Round 0: 96 jobs (epochs 1-10, 37,500 samples); round 1: 15 jobs (epochs 11-20, 75,000); round 2: 15 jobs (epochs 21-40, 150,000); 8 workers, 2 GPUs | Completed; 13 jobs failed with OOM |

Overall timeline of the day: Dec 15 from 18:10 (first dummy params) to 00:01 on Dec 16 (~6 h), with the center sweep as the serious run.

## 2. `sweep_gpu_center` detail (the valid run)

- Start ~22:53 (4098 s before the last log line, 00:01:36); first checkpoints at 22:57:27; last at 00:01:34.
- Round 0: 32 configs x 3 folds = 96 jobs, 10 OOM failures.
- Round 1: 13 failed jobs accumulated (3 more), 5 configs kept (budget 20 -> 40).
- Round 2: 5 configs x 3 folds = 15 jobs, epochs 21-40 with 150,000 samples.
- Summaries on disk: `summary_by_epoch.csv` (54 config x epoch rows) and `summary_per_fold.csv` (149 checkpoint-evaluation rows), 32 configs with checkpoints.
- Best config: **c029** @ epoch 20 — LSTM hidden=256, 2 layers, window=64, dropout=0, bidirectional, align=center, lr=1e-3, batch=256 -> `mean_exact=0.473`, `mean_mae=0.590` (3 LOOV folds).

## 3. Per-epoch performance (estimated, with caveat)

Estimates from timestamps of consecutive checkpoints of the same job. They are noisy: they include waiting under contention of 8 workers over 2 GPUs, so they are not a pure throughput benchmark.

| Segment | Samples/epoch | s/epoch/job (mean) | n |
|---|---|---|---|
| Smoke (epochs 1-3, 4 workers) | 10,000 | ~8-11 | 2 jobs with >=2 checkpoints |
| Round 1 (epochs 11-20) | 75,000 | ~102 (e10->e20 span: 1021 s mean) | 33 |
| Round 2 (epochs 21-40) | 150,000 | ~55-165 (highly variable) | 15 |

A round-2 job (~20 epochs x 150,000 samples) takes on the order of 30-60 min wall-clock under the 8-worker contention. Worker spawn overhead is ~1-2 s per worker (comment in `sweep.py`), negligible against the total.

## 4. Memory failures (OOM) and their effect on times

- `sweep_gpu` (first full sweep): the whole process died with an uncaught `torch.OutOfMemoryError` (traceback at the end of the log). With 8 workers over 2x 12 GB GPUs, configs with hidden=256 and window=64 requested peaks of ~2.7-3.8 GiB per process and did not fit. It produced no summaries.
- `sweep_gpu_center`: 13 of 126 jobs failed with CUDA OOM (10 in round 0, 3 in round 1; details in `outputs/lstm/sweep_gpu_center/failed.json`). This version of the sweep survives failed jobs (per-job try/except), so it completed.
- Effect on times: the OOM-failed jobs shorten the actual GPU time of each round; the 4098 s total corresponds to the jobs that did finish.

## 5. Notes for the report

1. Times are wall-clock on the machine where the runs happened (2x RTX 3060), not normalized benchmarks; they include contention and OOM failures.
2. The only per-run time measurement recorded is the sweep's `done in Xs` line; per-job times would require instrumenting `train_one` (not recorded today).
3. Phase 1-2 accuracy comparison (`outputs/lstm/experiments.csv`): lstm-k 0.458/0.614, gru-k 0.451/0.628, logistic 0.330/0.882, heuristic 0.297/1.049 (exact/mae). Caveat: `fase2_lstm_delta_k` and `fase2_gru_delta_k` have identical values (0.0740/2.4813); looks like a copy-paste duplicate, verify before citing delta_k in the report.
4. Source files (copies under `tested_models/lstm/outputs/lstm/`, mirroring the gitignored `outputs/lstm/` of the main repo):
   - `experiments.csv` (Phase 1-2).
   - `sweep_gpu_center.log`, `sweep_gpu.log`, `sweep_smoke_gpu.log`.
   - `sweep_gpu_center/`: `best.json`, `configs.json`, `failed.json`, `summary_by_epoch.csv`, `summary_per_fold.csv`.
   - `sweep_smoke_gpu/best.json`, `sweep_smoke_cuda/best.json`.
   - `sweep_gpu` left no summaries (crash); its only record is the log.