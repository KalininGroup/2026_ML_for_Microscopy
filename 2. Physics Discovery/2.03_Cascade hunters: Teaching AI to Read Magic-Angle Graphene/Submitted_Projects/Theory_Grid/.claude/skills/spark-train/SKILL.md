---
name: spark-train
description: How to run training, data generation and other long jobs on this DGX Spark (GB10, aarch64, unified memory, repository on NFS), and how to change the uv environment safely. Use before launching any run longer than a minute, when a job is slow, runs out of memory or fails on import, and before adding or upgrading a dependency.
---

# Jobs on the DGX Spark

## Machine

- One GB10 GPU and 20 Arm cores share 121 GiB of memory, so arrays held in RAM reduce what the GPU can use. `nvidia-smi` does not report memory here: use `free -h` or `torch.cuda.mem_get_info()`.
- The repository is on NFS, where creating a small file takes about 1.4 ms (0.01 ms on the local disk). Generated maps stay in a few large files under `~/.cache/cascade-sol/`.

## Measured rates

| Step | Maps per second |
|---|---|
| `data.simulate`, 20 processes with one BLAS thread each | 2200 (34 GB and 8 minutes per million maps) |
| Training with the default config, batch 512 | 6600, after about 1 minute of compilation |

- Without the BLAS limit the simulation is 12 times slower.
- Simulated maps are cached by a fingerprint of `simulate.py`, `canonical.py` and the dataset revision. Any edit of these files triggers a new simulation. Files with an older fingerprint are never read again and can be deleted.

## Launching a run

1. Try a change with `--training.steps 1000` first (2 minutes): the validation score is already close to its ceiling there.
2. Start long runs in the background, one training at a time.
3. Every run writes `runs/<name>/` with its config, a copy of the code, `metrics.jsonl` and the weights. Do not edit `src/` while a queue of runs is waiting: each run imports the code when it starts.
4. Choose between models by `nll` on the fresh validation maps, because the score saturates at 1. A `train_nll` far below `nll` means overfitting: add maps, not steps.

## The solvers

- IPT: ten of the 20 cores are fast (5-9 and 15-19). `taskset -c 5-9,15-19` keeps the 10 threads of `analysis/run_solver.py` on them: 4 minutes per cascade. The solver's own default of 16 threads, spread over both kinds of cores, takes twice as long.
- QMC: `analysis/run_qmc.py` uses every core, about 11 minutes per cascade and 40 seconds per neutral point. `NUMBA_NUM_THREADS` leaves some cores free and does not change the result.

## How many maps

Measured with 2000 steps (`analysis/data_size.py`): the `nll` on fresh maps falls from 0.18 at 1000 distinct maps to 0.0003 at 30,000 and stays there up to a million. The default of 100,000 maps (3.2 GB, 1 minute) leaves a margin. The maps differ in calibration, blur, background and noise only: new physics needs new cascades from the solver.

## uv environment

- `.venv` is a symlink to a directory on the local disk. If the link dangles (another machine, cleaned disk): `mkdir -p "$(readlink .venv)" && uv sync`.
- Add a dependency with `uv add`, use a one-off tool with `uv run --with <package>`, then run `uv run pytest`.
- torch is pinned to 2.14.1: its CUDA 13.0 build matches the installed driver. 2.15 is built for CUDA 13.2.
- Keep the `nvidia-cusparselt-cu13` override in `pyproject.toml` while torch pins 0.8.1. Without it every `uv run` reinstalls that library, which can break a job that is starting at that moment.
