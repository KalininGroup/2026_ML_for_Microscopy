# Running the tip alarm on the blind scans (challenge 3.10)

One command writes `predictions.csv` for the 50 blind scans. It calls your own `code/evaluation/blind_submit.py`, unchanged, with our
detector.

## 1. Environment

From the root of this repository:

```
conda env create -f copilot/detect/environment-cpu.yml
conda activate tip-alarm
```

Installation took 5 minutes and 1.7 GB.

This works with and without an NVIDIA graphics card. The `environment.yml` in the root is the environment of the whole project. It
also runs the commands below, but it installs only on a machine with an NVIDIA card.

## 2. Command

`AUBURN_ROOT` is the extracted blind-test package, the folder that holds `code/` and `data/blind_test/`.

Windows Command Prompt:

```
set AUBURN_ROOT=C:\path\to\challenge_3_10_participants_blind_test
python -m copilot.detect.blind
```

PowerShell:

```
$env:AUBURN_ROOT = "C:\path\to\challenge_3_10_participants_blind_test"
python -m copilot.detect.blind
```

Linux or macOS:

```
export AUBURN_ROOT=/path/to/challenge_3_10_participants_blind_test
python -m copilot.detect.blind
```

**Alarm level.** 0.5, the default of `blind_submit.py`, so no `--tau` is needed. The level of the model file `model_v3.npz` is 0.8743; our
detector rescales the probability it returns so that this level becomes exactly 0.5. No alarm line changes by it. Your script called
directly gives the same file:

```
python <AUBURN_ROOT>/code/evaluation/blind_submit.py --detector copilot.detect.submission:SubmissionDetector --manifest <AUBURN_ROOT>/data/blind_test/manifest.json --scans <AUBURN_ROOT>/data/blind_test --out predictions.csv
```

For this second form, the root of this repository must be on `PYTHONPATH`.

**Runtime.** About 45 s for 50 scans on an Intel i7-12700, one process, including the one-time compilation at the first start.

## 3. Output

`predictions.csv` in the current folder (`--out` changes it), one row per scan, with the columns of `blind_submit.py`:

| Column | Meaning |
|---|---|
| `scan_id`, `file`, `sha256` | copied from the manifest |
| `degraded` | 1 if the alarm went off, otherwise 0 |
| `predicted_class` | 0 without an alarm, otherwise the most probable kind of damage (1 to 4) on the last line |
| `onset_line` | line of the alarm, -1 without one |
| `p_deg_max` | highest damage probability in the scan, rescaled so that 0.5 is the alarm level |
| `p_class_0` ... `p_class_4` | class probabilities on the last line, not rescaled, so `p_class_0` is not 1 - `p_deg_max` |

Beside it, `predictions.png`: one small panel per scan with the damage probability over the lines, the alarm line and the named kind of
damage (with `--split val` also the true onset). The picture needs matplotlib, which both environments contain; the CSV does not depend
on it.

## 4. Check on the public val scans

With `AUBURN_ROOT` on the development package (gated containers and label manifests):

```
python -m copilot.detect.blind --split val
```

This writes `predictions_val.csv` and prints the scores computed with your `metrics.py`:

`FAR 0.20, missed 5, premature 4, valid 31 of 40, latency median 22.5 / mean 135.7 lines, macro-F1 0.696`

## 5. Tip radius and surface

The blind CSV has no reconstruction columns, so the command above does not use our network. `SubmissionDetector.finalize()` returns
`tip_radius_per_line` and `surface` after a scan, in the form that `score.py run` stores. They come from a neural network
(`copilot/learned/models/t3_doubletip.pt`).

```
python -m copilot.detect.submission
```

scores val with your harness, its causality audit and both reconstruction errors (radius RMSE mean 7.832 nm on 20 scans, surface RMSE
mean 2.671 nm on the 34 scans whose true surface can be regenerated). About 1 minute. It starts 5 processes with 4 threads each.

## Without a graphics card

Nothing changes. The alarm uses numpy and numba only. The network always runs on the CPU, also where a graphics card is present, with a
fixed number of threads and PyTorch's deterministic mode. On one Windows PC, the predictions for the 50 val scans were the same file, byte for
byte, in both environments, and the network's output on a test input was bit-identical with the card visible and hidden. On another processor or
operating system the last digits may differ; we have not run it there. The small environment resolves for Linux (x86-64) and macOS (Apple
Silicon), but was installed and run only on Windows.
