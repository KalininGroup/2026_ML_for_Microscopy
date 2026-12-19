# Task 1.23 — recorded-result reproduction (hybrid optical flow + selective DIC, simulation on 60 warped image pairs)

Run from anywhere, no arguments, Python 3.10+ standard library only:

```
python3 -I replay.py
```

It prints `PASS 1.23 replay: ...` and a `SCOPE:` line on success, or `FAIL 1.23 replay: <reason>` with exit status 1.
It takes about a second. It uses no network, writes nothing, and does not read the current directory.

## What the replay reproduces

It verifies size and SHA-256 of every file in `evidence/` against digests embedded in `replay.py` (extra, missing, linked or
altered files fail), then **recomputes** from the 60 recorded per-pair rows in `evidence/simulation_pairs.csv`:

| Quantity | Recomputed from rows | Recorded |
|---|---|---|
| Median of paired DIC time / hybrid time | 2.3923× | 2.392× (recorded interval [1.997, 3.065]) |
| Median hybrid / DIC displacement RMSE | 0.7924 | 0.792 [0.687, 0.862] |
| Median hybrid / DIC strain RMSE | 0.9412 | 0.941 [0.858, 1.067] |
| Median flow-alone / DIC displacement RMSE | 0.6423 | 0.642 [0.552, 0.719] |
| Mean shares: kept flow / DIC fallback / unreliable | 10.2% / 30.5% / 59.3% | same |
| Worst per-type median displacement ratio | crack 0.879 | 0.879 |
| Max pure-shift DIC axis bias (11 shifts × 3 crops) | 0.00906 px | 0.00906 [0.00863, 0.00970] |

Rejected cases it lists and re-derives:

* **Failed preset limits (recomputed, match `limits.csv`):** speed (median 2.392× is below 3×; recorded lower bound 1.997 is below 2×)
  and shares (30.5% to DIC is above 20%; 59.3% unreliable is above 15%). Displacement, strain, per-type, calibration and
  pure-shift bias limits pass.
* **3/60 pairs breached the accepted-flow allowance** (more than 10% of accepted vectors above 0.10 px): slipband 12039,
  patchloss 12040, patchloss 12042 (5%).
* **28/60 pairs accepted zero flow points** and are counted as no breach, so the calibration "pass" does not show useful coverage.
* 9/60 pairs kept more than 15% timing spread after retries. Medians split by the interruption: 2.03× (24 pairs, median
  load 14.8) before and 2.98× (36 pairs, median load 6.5) after, with different field compositions; the 51 stable pairs give 2.12×.

A separate pair bootstrap with the standard library (20 000 resamples, its own RNG) is checked to lie within 6% of the recorded
NumPy intervals. It is a consistency check, not a bit-for-bit reproduction of those intervals, which are carried as recorded values.

Recorded-only, digest-checked but **not** recomputable here: the real TIFF development pair (1.57×, 78.65% DIC fallback, flow
0.052 px from DIC), the BMP pair (99.98% flagged unreliable), and the single CC0 simulated 0.3 px outside check
(median vector error 0.0082 px hybrid versus 0.0031 px DIC). Neither real pair has displacement or strain truth.

## Honest scope

* This is an arithmetic replay of saved numbers from one finished run (final timestamp 2026-12-17 14:08:54 CET, 60 distinct
  seeds 12000–12059). It does not re-run image synthesis, optical flow, DIC, model training or any timing.
* The compact CSV was checked against the full saved result file for all 60 pairs at build time (zero mismatches, 15 fields). That
  large file and the checkpoint file are not staged.
* Timings depend on the machine and its load (median load 14.8 before and 6.5 after the interruption). Do not expect to
  reproduce 2.39× on other hardware, and no matched final speed claim for flow alone exists.
* Simulation only. Pair intervals resample pairs and cannot quantify generalisation to new specimens. Final crops come from
  two reference textures and can share pixels. The earlier easier benchmark cannot show improvement across rounds.
* Calibration passes partly because many pairs keep almost no flow. Failed fallback is counted in both fallback and
  unreliable shares; do not stack the shares as exclusive categories.

## Deeper-run recipe (not executed here)

Needs the original organiser reference frames, which are **not** in this folder, plus the saved frozen code archive
(`code/` of the saved 1.23 evidence, listed in its `SHA256SUMS`).

1. Copy the code archive to an empty folder. Remove any `out/final3_pairs.json` and `out/final3_inprogress.jsonl`; `final3.py`
   refuses to run if the final file exists. Keep `out/frozen3.json` and `out/model3_candidate.json`, because `final3.py`
   verifies code and model hashes and aborts on any change.
2. Create an environment with the pinned `requirements.txt` (numpy 2.5.5, scipy 1.18.1, opencv-python-headless 5.1.0.95,
   numba 0.68.1, matplotlib 3.11.2). Link the organiser images at `data/AI_DIC`. Use two threads, a warm Numba cache and a quiet machine.
3. `zsh run_all.sh` runs the unit tests. Scoring the 60 seeds uses `python -I final3.py`; recompute the headline with
   `python -I headline_check.py` (NumPy). Training from scratch is `zsh run_all.sh --full` on an unfrozen copy.
4. Expected: accuracy ratios close to the recorded ones if the same frames, seeds and package versions are used; the timing
   ratio will differ with hardware and load, so quote it only with the load. A new independent test needs new seeds and a new
   frozen plan, since these 60 are no longer untouched after scoring.

Run time was not measured for the full recipe, and no part of it was run for this package.

## Gaps

* Original frames and the large per-pair result file are excluded, so the primary pipeline output cannot be inspected here.
* No outside real-specimen validation; no real strain accuracy; real-frame confidence was too cautious (most points flagged).
* The recorded intervals, the development TIFF/BMP numbers and the outside check are carried as recorded values.
* The hash anchor for the evidence lives in `replay.py`. Someone who edits both the data and the embedded digests defeats the
  file check; they would still have to keep the recomputed ratios consistent with the recorded constants. Compare the SHA-256 of
  `replay.py` and the evidence files with those reported alongside this package.

See `ATTRIBUTION.md` for sources and licences.
