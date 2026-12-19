# 1.14 Sparse AFM force-curve reconstruction: reproducible package

Software subsampling of fully measured curves: each curve has 150 samples, 15 are kept and 135 are hidden and rebuilt. No instrument recorded fewer points. No new official, closed or run-once experiment is part of this package, and the locked final rows are never rescored.

**Claims replayed.**

- **Development rows 0-69** (7,000 saved per-curve rows for each of six rungs and three point counts, recomputed here): median curve error at 15 points is **5.70 %** for straight lines (the baseline) and **1.06 %** for the final method with chosen points. The learned method beats straight lines on 6,998 of 7,000 curves and in 7 of 7 folds. Learning accounts for 94.4 % of the gain, the choice of points for the rest.
- **Final rows 75-99**, scored once on 16 December 2026: **7.21 % to 1.07 %**. Per-curve final rows were never saved, so this is checked as saved aggregates across five files, not recomputed. The 2,500 final curves are neighbouring rows of one map, not independent cases; the honest unit is 5 blocks of 5 rows, better in 5 of 5.
- **Data size**, rebuilt from 302/166/32 bytes per curve and a 76,851-byte model: the 7,000-curve headline model needs 2,286,851 bytes for a 10,000-curve map, more than ordinary lossless compression (1,660,000 bytes). It breaks even at 14,678 curves. 1,000 calibration curves cost 666,851 bytes at 1.12 %.

## Offline command (about 1 s, Python 3.10+, standard library only)

```sh
python3 replay.py
```

No arguments, any working directory. It reads every file once and rejects any missing, extra, resized or modified file (size and SHA-256 against a table inside `replay.py`), checks the frozen-module digests named in the saved locked run, rebuilds the git tree id of `solver/`, then recomputes the ladder medians, fold wins and data-size totals from the saved rows and bytes. The checks are `if ... raise`, so `python3 -O replay.py` rejects tampering identically. Success ends with a `PASS` line giving scope and counts; any failure prints `FAIL` and exits 1. It prints its own SHA-256; compare it with the value your reviewer gave you, because `replay.py` is the root of trust.

## Deeper commands (development rows only; never the locked rows)

Work in a fresh copy so nothing lands in this package.

```sh
scratch=$(mktemp -d); cp -R solver "$scratch/"; cd "$scratch/solver"
python3 -B -m unittest test_ladder_datasize   # standard library only, 20 tests on saved rows and documents (4 skipped: they need the private paper folder)
uv run reproduce.py                           # development rows 0-69 from the nanosurf 2.0.7 example data
```

Both commands were run in a scratch copy on 18 December 2026 and passed (`reproduce.py` took 9 s with a warm `uv` cache and prints 5.70 and 1.06 % next to its saved values). `uv run reproduce.py` needs Python 3.12, `uv` and the packages in `requirements.txt` (nanosurf 2.0.7 with its SBS-PS example map, numpy, scipy, h5py; first run downloads many packages including Qt). It scores rows 0-69 only. **Never run `reproduce.py --final` or `final/check.py`**: rows 75-99 were scored once. `ladder/ladder.py` (about 3 minutes) regenerates `ladder_rows.csv.gz` from the same example data.

## Inputs and dependencies

- Offline replay: none beyond Python 3.10+.
- Deeper run: the SBS-PS example map inside the `nanosurf` 2.0.7 package (MIT licence). It is not copied here. No organizer files, models or private data are included.

## Pinned public clean solver (exact sources)

`solver/` is the 88-file tree `tasks/1.14-frane/solutions/frane` of commit `8884e4ff550541702a32f940514c6fdf3c54ba35` (branch `frane`), git tree id `59a7f78e2a7bc7dca76743755104264b8194aa8f`; `replay.py` recomputes that tree id from the bytes. To extract it again from a clone of the repository, without any run:

```sh
git rev-parse 8884e4ff550541702a32f940514c6fdf3c54ba35:tasks/1.14-frane/solutions/frane   # 59a7f78e2a7bc7dca76743755104264b8194aa8f
mkdir solver-copy
git archive 8884e4ff550541702a32f940514c6fdf3c54ba35 tasks/1.14-frane/solutions/frane | tar -x --strip-components=4 -C solver-copy
```

All files are unmodified originals. `SHA256SUMS` lists every file under `solver/` and `evidence/` (`shasum -a 256 -c SHA256SUMS` works too).

## Compact evidence files (`evidence/`, byte-identical to the solver copies)

| File | Content | Used for |
|---|---|---|
| `ladder_rows.csv.gz` | 126,000 per-curve errors (6 rungs x 3 point counts x 7,000 curves) | ladder medians, fold wins, p95, learning share |
| `ladder.json`, `ladder.txt` | recorded ladder and final block | comparison with the recomputation |
| `result_locked.json`, `locked.txt`, `final_rows.json`, `LOCKED_RUN.json`, `CHOICE.txt` | locked final-row aggregates and frozen digests | 7.21 to 1.07 % cross-check |
| `datasize.json`, `model_bytes.json`, `ntrain_final_method_15.txt` | bytes and accuracy per calibration size | data-size arithmetic |
| `new_material_final.json`, `final3.txt` | new-material and third-dataset tests | limitations |

No raw curves, private, blind or model files and no absolute local paths are included.

## What passing does and does not show

Passing shows that the saved rows, the frozen-module digests and the pinned tree agree and give the numbers above. It does not show generalisation to another sample, probe or instrument.

## Limitations

- One map. Development and final rows are neighbouring rows of the same 100 x 100 map, so the 2,500 final curves are not independent. Earlier simpler methods had seen part of the final rows.
- The 7.21 to 1.07 % headline is replayed from saved aggregates only. Its per-curve rows were never saved and the locked rows are not rescored. Frozen modules `a/a2` and `b/b_qr` named in `LOCKED_RUN.json` are not in the public tree, so only `a/a1`, `b/b_even`, `a/a.py` and `b/b.py` digests are checked.
- The development ladder carries selection optimism (about 60 variants compared on those rows).
- Reduced sampling is simulated in software. Whether an instrument can record 15 of 150 points is not tested.
- The headline model needs 7,000 calibration curves and is larger than lossless compression for this map. Useful operating points are 200 to 1,000 calibration curves (451 to 667 kB, 1.25 to 1.12 %).
- Without new full curves of a new material the learned method loses to straight lines (9.93 % against 4.02 % in the saved new-material split of the same map); with 50 full curves it wins (1.51 %).
- The third dataset's planned main claim failed (final3.txt contains 15 FAIL lines across areas and sampling fractions).
