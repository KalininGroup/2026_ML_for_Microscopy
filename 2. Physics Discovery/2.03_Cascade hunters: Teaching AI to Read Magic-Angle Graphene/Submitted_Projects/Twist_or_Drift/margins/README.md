# margins: a locked test of "trust the angle when the chi-square gap to another angle is large"

Self-contained study folder. Result and caveats: `ACCOUNT.md`. Protocols: `PREREG.md` (main test), `PREREG_C2.md`
(second test). Everything here is synthetic: public forward model, public IPT library, CT-QMC reference tables of the
official data set (G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024)), and twelve IPT runs made with tbg-ipt that
are absent from the library. No measured scan, no author angle and no scored prediction is read or written.
AI assistance: design, code, runs and text by Claude, reviewed by Codex.

## Requirements

- Python 3.12 with numpy, scipy, numba and the official `cascade_hunters` kit; `CASCADE_HUNTERS_DATA` pointing to the
  official data (86 IPT templates, `theory/qmc/cascade_plot_{2,3,6}`, one dev map for the axes).
- `PYTHONPATH` pointing to the `src` folder of the public package (modules `chid`, `chreal`).
- `OFFGRID`: a folder with `ipt_{101_60_80,103_60_80,103_70_80,105_60_85,107_50_80,107_60_80,109_60_80,109_80_80}.npz`.
  `BOUNDARY`: a folder with `ipt_{096,098,112,114}_60_80.npz`. Arrays `nu`, `w`, `Af`, `Ac`. Digests in `LOCK.json`.
- One CPU thread. About 2 s per fit; 440 fits in total.

## Commands

```
export PYTHONPATH=/path/to/package/src CASCADE_HUNTERS_DATA=/path/to/official/data

# 0. pilot (fits no test condition): geometry of all maps, parity with the earlier control, timing
python pilot.py --offgrid OFFGRID --boundary BOUNDARY --out pilot.json

# 1. main test: 23 spectra, 31 material-library combinations x 2 windows x 4 blocks = 248 fits
python lock.py --offgrid OFFGRID --boundary BOUNDARY --check          # current files against LOCK.json
python run_test.py --offgrid OFFGRID --boundary BOUNDARY --out stats.jsonl [--budget SECONDS]   # resumable
python analyze.py --stats stats.jsonl --out summary.json --table TABLE.md --expect-rows 248
python verify.py [--refit 5 --offgrid OFFGRID --boundary BOUNDARY]    # self-check, separate code path
python posthoc.py --stats stats.jsonl --out posthoc.json              # exploratory, written after the results

# 2. second test (C2): 24 further library members x 2 removals x 2 draws x 2 windows = 192 fits
python confirm2.py --run [--budget SECONDS]                           # needs LOCK_C2.json; resumable
python confirm2.py --analyze
python verify2.py                                                     # self-check of C2 and of the conventions

# 3. clean rebuild of both tests in a new folder and comparison with the shipped statistics
bash rebuild.sh OFFGRID BOUNDARY WORK_DIR                             # prints REBUILD IDENTICAL
```
`run_test.py` and `confirm2.py --run` refuse to start unless the lock file is present and the digests of the protocol
and code match. To repeat the study from zero with changed code, delete the lock and write a new one
(`python lock.py --offgrid OFFGRID --boundary BOUNDARY`, `python confirm2.py --lock`); that is a new study.

## Manual verification without running a fit

Every row of `stats.jsonl` and `confirm2_stats.jsonl` holds `chi2`, the 86 x 4 table of the fitter (members in sorted
name order; profiles noisy-tip, warm-broad, miscalibrated, mixed; `null` for a member removed before fitting).
For a row: c[k] = min over the four profiles; best = argmin c (first minimum on a tie); fitted angle = angle of best;
margin = (min of c over members with another angle - c[best]) / c[best]; wrong = |fitted angle - truth[0]| > 0.02;
edge = fitted angle equals the smallest or largest angle among the members in use; loss = c[best] / npix.
R1 trusts a row if margin >= 0.10; R2 if margin >= 0.10 and not edge. `verify.py` and `verify2.py` do exactly this
and recompute the tables of `summary.json` and `confirm2_summary.json`.

## Reading the verdict rules

- A material is "flagged" if at least half of its observations in a condition have margin < 0.10 (one of two in `clean`).
- C2: SUPPORTED needs a trusted wrong rate of at most half the base rate and a 95 % material-bootstrap interval of the
  difference below zero; NOT ESTIMABLE means fewer than 10 trusted calls or fewer than 5 wrong calls in the whole set.
- Intervals resample materials (2,000 draws; seeds 20261718 main, 20261720 post hoc, 20261723 C2).
- Map seeds: `SeedSequence([20261717, material_index, rep])`; C2 uses material_index = 1000 + library index;
  the C2 sample of members uses `default_rng(20261722)`.

## Files

| File | Role |
|---|---|
| `PREREG.md`, `LOCK.json` | protocol and lock of the main test (22:33:00Z) |
| `PREREG_C2.md`, `LOCK_C2.json` | protocol and lock of the second test (22:46:44Z) |
| `mcommon.py` | materials, rendering, windows, statistics (locked) |
| `pilot.py`, `pilot.json` | pilot and its record |
| `run_test.py`, `stats.jsonl` | main run and its sufficient statistics (248 rows) |
| `analyze.py`, `summary.json`, `TABLE.md` | locked analysis and its output |
| `posthoc.py`, `posthoc.json` | exploratory decomposition (not locked) |
| `confirm2.py`, `confirm2_stats.jsonl`, `confirm2_summary.json` | second test: run, statistics (192 rows), analysis |
| `verify.py`, `verify.json`, `verify2.py`, `verify2.json` | self-checks and their records |
| `rebuild.sh`, `REBUILD.txt` | clean rebuild and its record |
| `ACCOUNT.md` | result, effect sizes, limits, departures |
| `SHA256SUMS` | digests of all files above |

Not included: the off-library IPT runs and the CT-QMC tables themselves (inputs, identified by digest in `LOCK.json`).
