# 2.7 AFM digital twin, contact and tapping mode: reproducible package

Simulation only. No instrument, micrograph or measured amplitude/phase-distance data is involved, and no new official, closed or run-once experiment is part of this package.

**Claims replayed.**

- **Written checks.** 25 criteria were written before each run. **20 of 25 are met, 5 are missed** (T4, C6, A3, A5, A6). It was 19 of 25 before the 17 December fix of the tapping kernel; only check T3 changed status.
- **Energy fix (headline).** Check T3, the lossless energy balance of tapping mode at the default 256 time steps per period, over 7 saved conservative cases: maximum dissipated energy per cycle **0.01258884 nN nm** with the old kernel (the baseline, limit 0.001, FAIL) and **0.00001374 nN nm** with the fixed kernel (PASS). The old kernel only passed at 1024 steps (0.00092).
- **Independent check** against a scipy DOP853 reference with limits written first: 3 of 4 cases within limits. The stiff SiO2 case misses its own energy limit of 1e-4 nN nm at 256 steps (3.6e-4); it is 9.0e-5 at 512 and 1.7e-5 at 1024 steps. The limit was not moved.

## Offline command (about 1 s, Python 3.10+, standard library only)

```sh
python3 replay.py
```

No arguments, any working directory. It reads every file once and rejects any missing, extra, resized or modified file (size and SHA-256 against a table inside `replay.py`), checks `results/results.json` against its stored digest, rebuilds the git tree id of `solver/`, and recomputes the pass/fail counts, the T3 energy error from the saved per-case rows, the old-kernel step sweep and the independent-check verdicts (against the limits in `PREDECLARED.md`). The checks are `if ... raise`, so `python3 -O replay.py` rejects tampering identically. Success ends with a `PASS` line giving scope and counts; any failure prints `FAIL` and exits 1. It prints its own SHA-256; compare it with the value your reviewer gave you, because `replay.py` is the root of trust.

## Deeper commands (resimulate the twin; no external data)

Work in a fresh copy so no output lands in this package.

```sh
scratch=$(mktemp -d); cp -R solver "$scratch/"; cd "$scratch/solver"
uv run reproduce.py          # about 2 minutes; or: pip install -r requirements.txt && python3 reproduce.py
uv run --with numpy --with scipy --with matplotlib python -B -m unittest discover -s tests   # 36 unit tests incl. tests/test_energy_conservation.py (after reproduce.py has compiled the kernels; with pip-installed packages: python3 -B -m unittest discover -s tests)
```

`reproduce.py` compiles the C kernels (needs `cc`, `clang` or `gcc`; macOS `xcode-select --install`), runs the unit tests, known-answer checks, post-hoc follow-ups, trends and literature comparisons, writes `results/` and prints the pass/fail table with the SHA-256 of all numbers, which should equal `evidence/results.sha256`. `--page` also rebuilds the HTML page (about 6 more minutes). Requirements: numpy, scipy, matplotlib (`requirements.txt`); no downloads. Windows is not supported.

Both commands were run in a scratch copy on 18 December 2026 (offline, with a warm `uv` cache) and passed: `reproduce.py` took 128 s, reported the 5 expected misses (T4, C6, A3, A5, A6) and printed the results SHA-256 `a3e977e4d986dc4c845705f4edc53839648c4a68b8c976d6148141cbcca47070`, identical to the stored one; the 36 unit tests passed. The compiled kernels and results of such a run belong in the scratch copy, not here.

## Inputs and dependencies

- Offline replay: none beyond Python 3.10+.
- Deeper run: numpy, scipy, matplotlib, a C compiler. No organizer data, no instrument data, no models.

## Pinned public clean solver (exact sources)

`solver/` is the 115-file tree `tasks/2.7-frane/solutions/frane` of commit `8884e4ff550541702a32f940514c6fdf3c54ba35` (branch `frane`), git tree id `5b31fbb8e6c3a750c75cd426751496d454f58b13`; `replay.py` recomputes that tree id from the bytes. To extract it again from a clone of the repository, without any run:

```sh
git rev-parse 8884e4ff550541702a32f940514c6fdf3c54ba35:tasks/2.7-frane/solutions/frane   # 5b31fbb8e6c3a750c75cd426751496d454f58b13
mkdir solver-copy
git archive 8884e4ff550541702a32f940514c6fdf3c54ba35 tasks/2.7-frane/solutions/frane | tar -x --strip-components=4 -C solver-copy
```

All files are unmodified originals (7.4 MB, no compiled files). `SHA256SUMS` lists every file under `solver/` and `evidence/` (`shasum -a 256 -c SHA256SUMS` works too).

## Compact evidence files (`evidence/`, byte-identical to the solver copies)

| File | Content | Used for |
|---|---|---|
| `summary_pass_fail.json`, `before_summary_pass_fail.json`, `before_after_energy_fix.json` | 25 items after and before the energy fix | 20 of 25, 19 of 25, only T3 changed |
| `checks_tapping.json`, `before_checks_tapping.json` | per-case T1 to T6 rows after and before | T3 energy rows (7 + 7 cases) |
| `checks_energy_posthoc.json` | old and fixed kernel at 256 to 2048 steps | baseline step sweep |
| `independent_results.json`, `independent_report.txt`, `PREDECLARED.md` | DOP853 reference, limits written first | 3 of 4 verdict |
| `trends_contact.json`, `trends_tapping.json` | trend tables | non-numerical misses (C6, A3, A5, A6) |
| `results.sha256` | SHA-256 of all numbers | digest of `solver/results/results.json` |

No raw, private, blind or model files and no absolute local paths are included.

## What passing does and does not show

Passing shows that the saved results, the stored digest and the pinned tree agree and give the numbers above. It does not show that the twin matches a real instrument.

## Limitations

- Simulation only and uncalibrated: no measured amplitude or phase versus distance, no micrograph, no hardware record. Physical validation is open.
- Five of 25 written checks are missed (T4 branch agreement 0.9434 against 0.95 and hysteresis 0.145 against 0.2; C6 gain slope -0.42 against the predicted -1.3 to -0.7; A3, A5, A6 trend predictions). A5 was a wrong prediction. The energy check passed only after a later fix of the simulator; the limit was not changed. The two diagnosis tests failed, were made with earlier code and are not rerun.
- The seven review fixes of 17 December and the energy fix were made after the first scoring of the 25 checks.
- The independent check missed its own energy limit on the stiff sample at the default time step; use 512 or 1024 steps for stiff samples.
- The replay recomputes from saved aggregates and per-case rows of the T3 check, the pass/fail table and the independent check. It does not recompute images, trends, literature comparisons or the page; the review-fix before/after stays as recorded.
- The stored digest was reproduced once in a scratch copy on the same machine (macOS, Apple clang via `cc`); other compilers or platforms may differ in the last digits.
