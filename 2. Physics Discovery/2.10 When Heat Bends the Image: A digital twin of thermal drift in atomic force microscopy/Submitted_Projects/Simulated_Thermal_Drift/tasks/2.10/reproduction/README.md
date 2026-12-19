# 2.10 AFM thermal drift twin: reproducible package

Simulation only. No instrument was used and no new official, closed or run-once experiment is part of this package.

**Claim replayed.** On 40 simulated instruments with 4 early temperature holds each (160 paired cases), the mean 3D drift over a 512 s scan falls from **108.0 nm** (no correction, the baseline) to **6.31 nm** (sensors-only slow-lag bank). 160 of 160 cases improve. Per axis, none to bank: X 47.7 to 2.13, Y 27.9 to 1.55, Z 87.0 to 5.08 nm.

## Offline command (about 1 s, Python 3.10+, standard library only)

```sh
python3 replay.py
```

It needs no arguments and works from any directory. It reads every file once, rejects any missing, extra, resized or modified file (size and SHA-256 against a table inside `replay.py`), recomputes the digests of the frozen code, rebuilds the git tree id of `solver/`, and recomputes the headline from `evidence/repro_cases.csv` (320 saved rows). Its checks are ordinary `if ... raise` code, so `python3 -O replay.py` rejects tampering identically. Success ends with a `PASS` line giving scope and counts; any failure prints `FAIL` and exits 1. It prints its own SHA-256, which you should compare with the value your reviewer gave you, because `replay.py` is the root of trust.

## Deeper command (resimulates the saved comparison, not the one-shot final run)

Use a fresh copy so no output lands in this package, then run the pinned solver's own entry point. It needs `numpy`, `scipy`, `matplotlib` (`requirements.txt`) and about 15 to 30 s.

```sh
scratch=$(mktemp -d); cp -R solver "$scratch/"; cd "$scratch/solver"
python3 -B test_package.py        # standard library only, 9 tests on saved numbers
uv run reproduce.py               # or: pip install -r requirements.txt && python3 reproduce.py
```

`reproduce.py` verifies `FREEZE.txt`, repeats the 7 physics checks, rebuilds programme tables and figures, prints the stored frozen summary, replays the original stress setting (108 to 6.3 nm) and repeats the simulator checks. It does **not** run `final.py` or `stress/stress.py final`; never run those, the final test was scored once. Both commands above were run in a scratch copy on 18 December 2026 and passed.

## Inputs and dependencies

- Offline replay: none beyond Python 3.10+.
- Deeper run: numpy, scipy, matplotlib; optional `uv`; optional ffmpeg only for `--movie`. No organizer data, no network, no models.

## Pinned public clean solver (exact sources)

`solver/` is the 48-file tree `tasks/2.10-frane/solutions/frane` of commit `8884e4ff550541702a32f940514c6fdf3c54ba35` (branch `frane`), git tree id `a43547a05f7b3a111223370f50379d4fa8bc600d`. This is the same tree as in the public pinned tree of commit `a67ca198acefed904f0e65f25682fbba98ad0277`. `replay.py` recomputes that tree id from the bytes. To extract it again from a clone of the repository, without any run:

```sh
git rev-parse 8884e4ff550541702a32f940514c6fdf3c54ba35:tasks/2.10-frane/solutions/frane   # a43547a05f7b3a111223370f50379d4fa8bc600d
git archive 8884e4ff550541702a32f940514c6fdf3c54ba35 tasks/2.10-frane/solutions/frane | tar -x --strip-components=4 -C solver-copy
```

Create `solver-copy/` first. All files are unmodified originals. `SHA256SUMS` lists every file under `solver/` and `evidence/` (`shasum -a 256 -c SHA256SUMS` works too).

## Compact evidence files (`evidence/`, byte-identical to the solver copies)

| File | Rows | Used for |
|---|---:|---|
| `repro_cases.csv` | 320 | headline, per-axis means and paired wins, recomputed from rows |
| `repro.json` | 1 | recorded means, intervals, seed 20763936102164, gap 6.9e-10 nm to the earlier run |
| `final_summary.json` | 1 | frozen-test aggregates: baseline methods, late hold, freeze digest |
| `final_verdicts.json` | 12 verdicts | H1 to H6, two failed |
| `stress_final_summary.json` | 22 planned plus dose cases | stress verdict words |

No raw, private, blind or model files and no absolute local paths are included. The one-shot per-case table `final_cases.csv` (SHA-256 `cab025809208eac186d4818d0b19a59787885b15029eb9e953fce45b52eb3e50`, 84,321 bytes) is deliberately not in the public tree and is not shipped here.

## What passing does and does not show

Passing shows that the saved rows, the frozen-code digests (`12e27b09...` final, `a5865c6d...` stress) and the pinned tree agree and give 108.0 to 6.31 nm. The bootstrap interval in the printout is a standard-library re-estimate (seed 0) and agrees with the recorded numpy interval within 0.5 nm (baseline) and 0.1 nm (corrected).

## Limitations

- Simulation only. Part sizes, heat capacities, links, sensor positions and noise (0.02 K), and the cantilever bending (-15 nm/K) are assumed round numbers; absolute nanometres depend on them.
- The replayed rows are the saved replay of the original setting, which matches the frozen run to 7e-10 nm. The per-case rows of the one-shot final run are not available; its other aggregates (old two-lag 24.2 nm, instant map 48, rate before scan 825, uncalibrated Kalman 207) are checked for consistency only.
- 15 min into a hold the sensors-only method was worse than no correction in 10/160 cases and lost to a straight line between end re-visits in 144/160.
- Pre-registered H2 (mixed calibration) and H6 (pre-scan tracking) failed.
- Calibration costs 3.15 h of instrument time per instrument. The live re-visit rows assume a re-visit costs no scan time and may look 1 s ahead.
- Stress test of 22 planned cases: 17 hold, 4 degrade, 1 breaks. A main-sensor lag of 40 s that appears after calibration gives 111 nm and all four sensors lagging 60 s gives 157 nm, against 125 nm uncorrected. Time-varying sensor offsets are not covered.
- A passing replay does not certify any real instrument, only agreement with the saved simulation results.
