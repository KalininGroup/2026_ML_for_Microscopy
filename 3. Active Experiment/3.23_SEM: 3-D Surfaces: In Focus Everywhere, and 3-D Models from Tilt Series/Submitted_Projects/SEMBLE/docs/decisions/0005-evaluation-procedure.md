# 0005: Evaluation procedure: seed split and the standard S2 evaluation

Date: 2026-12-16
Decided by: proposed by Boris, for the reviewer-merger and Nemanja to approve
Status: proposed. `INTERFACES.md` does not change.

## Context

Until now solvers were compared on one or two seeds, mostly seed 3, which is also the seed the S2 settings were tuned
on. That is not enough:

- Seeds differ a lot. The current best solver (`s2_subframe_fit`) scored 0.15 to 0.25 on S2-a seeds 0 to 2, and an
  earlier version of it scored 0.007 on seed 2 and 0.152 on seed 3 on the live twin.
- Seed 3 is an unusual seed: its hidden WD read-back offset is -4.1 um, near the edge of what the other seeds have.
- The organisers score secret seeds, so what counts is the mean over unseen seeds, not the best seed.

We need a fixed split of the practice seeds, a standard evaluation that takes about half an hour on one machine, and
rules for reading its numbers.

## Decision

### 1. Seed split

Practice seeds are 0 to 999 (`mlm3` gives the truth only below 1000; seeds from 1000 up are the organisers').

| Split | Seeds | Use |
|---|---|---|
| train | 0 to 799 | Tuning, training, any experiment, dense stacks for offline work |
| val | 800 to 849 | Comparing solvers and choosing settings |
| test | 850 to 899 | Final numbers for the summary and the paper. Run rarely, never tune on it |
| reserved | 900 to 999 | Untouched. A spare test set if test gets used up. The bench refuses these seeds without `--allow-reserved` |

The split is by seed, never by episode. S2-a and S2-b with the same seed show the same specimen (the S2-b field is the
centre half of the S2-a field), with the same hidden WD offset and astigmatism. The same holds for S2-c and S2-d. So
the episodes of one seed are not independent, and a seed belongs to one split for all tasks.

The old `holdout` set (500 to 509) is inside train now. It stays in `SEED_SETS` so old commands still run.

### 2. Is it one distribution? (checked)

Ground truth of the task field for 10 random seeds from each of train, val and test, for all four S2 tasks
(120 frames, `last_truth`, practice seeds only):

| Task | Relief span, 1 to 99 % (um): train / val / test |
|---|---|
| S2-a | 5.4 ± 5.4 / 6.9 ± 5.0 / 4.5 ± 2.2 |
| S2-b | 3.7 ± 4.7 / 4.2 ± 4.8 / 4.1 ± 2.1 |
| S2-c | 69.0 ± 1.9 / 68.4 ± 2.6 / 69.9 ± 2.0 |
| S2-d | 65.2 ± 3.7 / 63.5 ± 3.1 / 63.7 ± 4.5 |

The hidden WD offset is one value per seed, shared by all S2 tasks: mean 1.3 / 0.6 / 0.2 um, standard deviation
2.9 / 3.3 / 2.8 um (train / val / test), range -5.8 to +5.5 um.

Of 28 Kruskal-Wallis tests (7 features: span, height standard deviation, median height, median slope, fraction of
steep pixels, particle fraction, offset; 4 tasks), 2 are below p = 0.05 (S2-d median slope 0.02 and steep fraction
0.04). That is about what 28 tests give by chance. We treat the splits as one distribution.

Two things matter for small seed sets:

- Tin balls have a heavy tail. About 1 seed in 10 has a ball of about 20 um (train 673, val 847; val 844 has 11 um),
  against a median span of 4.5 um on S2-a. One such seed moves a 10-seed mean. None is in val-fast (800 to 809).
- The hidden WD offset changes per seed with a spread of about 3 um, comparable to the depth of field on tin balls
  (2 to 4 um). A fixed WD range tuned on one seed will miss on others.

### 3. The standard evaluation: val-fast

```sh
python -m bench.eval --solver <name> [--params '{...}'] [--baseline <folder of an earlier evaluation>]
```

- Tasks S2-a to S2-d, seeds `val-fast` = 800 to 809, so 40 episodes. Harness backend, as the rest of the bench.
- Each episode runs in its own process with a limited number of threads (`--threads`, default 4). A crash or an
  out-of-memory kill loses one episode. Such an episode is retried once, alone, at the end, and then counts as failed.
- Long tasks start first (S2-d, then S2-c, ...), so the batch ends close to (sum of episode times) / workers.
- Output: `runs/evals/<time>_<solver>_<seeds>/summary.json` and `summary.md`. The run records go to the usual place.
- `--seeds val` (50 seeds) for a closer look at a candidate, `--seeds test` for final numbers only.

### 4. How to read the numbers

- A failed episode scores 0, as it would on the organisers' seeds.
- Per task: mean, standard error over seeds, minimum, and the factors (in-focus fraction, height RMS, instrument
  time, frames), so we see where the score goes.
- The S2 score is the mean of the four task means, as in the challenge.
- Compare solvers paired, on the same seeds (`--baseline`). The bench is deterministic (the dev machine, a second
  machine and the team server give bit-identical results), so a baseline is run once and reused. The S2 difference is
  computed per seed (mean over the tasks of that seed), so the tasks of one specimen are not counted as independent.
- With 10 seeds, a paired difference smaller than about two standard errors is noise. Confirm a promising change on
  `--seeds val` before calling it an improvement.

### 5. Baseline (current best solver)

`s2_subframe_fit`, default parameters, commit 50e8ff6, val-fast:

| Task | Mean | SE | Min | In focus | Height RMS (nm) | Instrument time (s) | Frames | Wall per episode (s) |
|---|---|---|---|---|---|---|---|---|
| S2-a | 0.123 | 0.042 | 0.000 | 0.68 | 1769 | 38.9 | 7 | 83 |
| S2-b | 0.125 | 0.050 | 0.000 | 0.64 | 2195 | 66.3 | 12 | 142 |
| S2-c | 0.005 | 0.000 | 0.004 | 0.79 | 13412 | 55.3 | 10 | 157 |
| S2-d | 0.003 | 0.000 | 0.002 | 0.41 | 13707 | 126.6 | 23 | 345 |

**S2 score: 0.064.** 40 episodes, none failed. Batch wall time 761 s with 10 workers x 4 threads on a shared
192-core machine; about an hour with 3 workers on a 13 GB machine (estimate from the episode times).

Per seed, S2-a scores 0.236, 0.008, 0.095, 0.192, 0.047, 0.003, 0.296, 0.347, 0.004, 0.000 (seeds 800 to 809), and
S2-b follows the same pattern. Four of ten seeds (801, 805, 808, 809) score near 0 on both tin-ball tasks. Two of
them have a hidden offset of about -5.8 um, the other two do not, so the offset is not the whole story. We have not
looked into the cause yet. This is lower than the 0.20 / 0.25 we saw on seeds 0 to 2, which is the point of using
more seeds.

### 6. Resources

Memory per episode is the first limit, then CPU threads. Measured on the harness:

| | Peak memory of one episode |
|---|---|
| S2-a, S2-b (tin balls) | about 2 to 2.3 GB |
| S2-c, S2-d (paper) | about 3.2 GB |

- Default workers: min((RAM - 2 GB) / 3.5 GB, CPUs / 8). A 13 GB machine runs 3 episodes at a time.
- Without a thread limit, numba, OpenMP and BLAS each start one thread per core in every process. On a shared
  192-core machine that gave about 800 threads per process and a load average above 1000, and 30 parallel processes
  were only 1.7 times faster than one. `bench.eval` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` per episode. Results are bit-identical with 2, 8 or unlimited threads
  (checked on S2-a seed 3), and 2 threads was faster than 8. More workers is not always faster.
- The team server (4 vCPU, 8 GB shared with the two twins and the web app) fits 1 episode at a time. val-fast there
  takes about 3 hours and blocks the bench queue, so run evaluations on a machine with 16 GB or more.

## Consequences

- Everyone comparing solvers reports val-fast numbers from `bench.eval`, with the baseline folder they compared to.
  Rows go into `docs/EXPERIMENTS.md` as before.
- Tuning happens on train seeds. val is for choosing. test is run for the final numbers, and the summary and the
  paper report test numbers.
- Seeds 900 to 999 stay untouched.
- `bench/run.py`: `SPLITS`, new seed sets `val-fast`, `val`, `test`, `split_of()`, `split` in run.json, the
  reserved-seed guard. `bench/eval.py` is new. The web app and the existing commands keep working.

## Alternatives considered

- **Split by episode (task and seed).** Leaks: S2-a and S2-b of one seed share the specimen and the hidden offset.
- **More seeds in the fast set.** 20 seeds would halve the variance but take an hour or more on a 13 GB machine.
  `--seeds val` covers that when it is needed.
- **Tune and report on the same seeds.** That is how seed 3 happened.

## Open questions

- **The final evaluation runs on the twin, not on the harness.** The organisers answered: they score on option A (the
  EDMORE SEM twin), 3 secret seeds per task, with a hand-in `solution.py` that has `solve_s2(session)` and
  `solve_s3(session, out_path)`, and a hard limit of 1.5 h per seed. On the twin `clock_s` is wall time, with each grab
  counted at its scan time, so our computation between frames costs score there and costs nothing on the harness. The
  harness is a proxy. A twin backend for `bench.eval` (several twin processes, one per worker) is the next step, and
  the val-fast numbers on the harness should be checked against it.
- The harness ignores the detector brightness and contrast (`AP_BRIGHTNESS`, `AP_CONTRAST`): frames at 46/46 are
  byte-identical to 50/50 (found by a separate check on the stack acquisition, not repeated here). Those settings,
  and anything else that only changes the image on the twin, can only be tested on the twin.
- S3 is not part of val-fast yet. An S3 episode on the harness takes up to about 20 minutes and 2 GB, so it needs its
  own, rarer evaluation.
