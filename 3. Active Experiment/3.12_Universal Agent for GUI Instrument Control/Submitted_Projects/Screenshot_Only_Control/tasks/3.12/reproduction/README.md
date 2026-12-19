# Task 3.12 · Screenshot-only microscope control · reproducibility pack

Simulation only. This pack lets anyone recompute the reported scores from saved numeric rows. It does **not** re-run the controller. Python 3.10+ and the standard library are enough.

```sh
python3 replay.py        # no arguments; any working directory
```

Expected: a table with the recomputed numbers below, then `PASS` and a scope statement. Any change to `evidence/rows.json` or to a recomputed value stops the script with `FAIL` and exit code 1, also under `python -O` (explicit checks, no `assert`).

## What the replay shows

Local organizer harness, seed 2026, one completed run per level on one Mac mini (17 Dec 2026, both exit 0). Six simulated layouts per level (TEM 300 kV, TEM 200 kV, SEM; two layouts each; two window placements).

| Level | Composite | Parse | TEM 300 kV | TEM 200 kV | SEM | Actions passed | Scored rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · docked panels | 0.994845 | 0.954433 | 0.989339 | 0.997678 | 0.997519 | 46/46 | 52 |
| 2 · floating panels | 0.997324 | 0.976733 | 0.997356 | 0.997061 | 0.997556 | 46/46 | 52 |

Scoring rule recomputed by the script: 52 rows per level = 6 partial-credit parse rows + 46 binary actions (18 + 18 + 16 rows for the three GUIs). The harness averages rows within each GUI and then the three GUI means equally. The script recomputes this from the rows and also checks it against the saved harness result (`score`, `parse_score`, per-GUI means, tolerance 1e-12).

## Seed-828 development disclosure (keep both numbers)

Versions were chosen on seeds 828–831 before the official seed. Seed-828 Level 1 stopped with exit 1 after all 36 TEM rows and before any SEM row (`SEM twin not reachable`, connection refused; the startup cause is unknown). Two treatments of that run exist:

| Statistic | Value | Threshold |
|---|---:|---:|
| Level 1, four seeds, crashed seed-828 run counted as zero | **0.746883** | 0.972 (not reached) |
| Level 1, original seed-828 TEM rows (both failures kept) + separate SEM-only continuation | **0.986112** | 0.972 (reached) |
| Level 2, four seeds | 0.992642 | 0.983 (reached) |

The combination rule was written after the TEM results were known and before the SEM result. Only the second treatment cleared the Level 1 threshold. Retained failures: TEM 300 kV image storage (layout 82801), TEM 200 kV defocus sequence (82810), seed 829 Level 2 TEM 200 kV beam diameter (82911).

**SEM caveat (separate).** The SEM-only continuation (16 rows, SEM mean 0.9973375, same freeze, same SEM layouts 82820/82821) starts the shared random stream at a different point than a full run. Its magnification choices and call sequences can therefore differ from what a full seed-828 run would have produced. Its standalone composite (0.332) contains zeros for the two absent TEM GUIs and is not a score of the system.

## What is not shown

- No matched same-seed screenshot baseline (an earlier do-nothing run, 0.095, used unmatched conditions and is unverified).
- No physical instrument, arbitrary vendor layout or arbitrary specimen result. Instrument type and level are supplied to the controller by the harness; the harness scorer has separate simulator-side access.
- One run per level, so no run-to-run spread.
- Not re-run here: simulators, YOLO detector, OCR, controller. Not verified: fresh-environment installation or end-to-end reproduction.
- The SHA-256 pin detects edits to the rows file. It does not prove the rows equal the original logs; the original logs and results are not bundled. Their digests are in `evidence/source-digests.json` for anyone holding the originals.

## Full code versus offline replay

| | Offline replay (this folder) | Full code and live run (not in this folder) |
|---|---|---|
| Content | `replay.py`, 520 numeric rows, digests | frozen controller `agent.py` (SHA-256 `25e490a40e7d1d8a1679b7301981a997aa5ccd7c3c894cd70e2720ae130ba02d`), detector weight and labels, `run.sh`, pinned `requirements.txt`/`constraints.txt`, setup notes |
| Needs | Python 3.10+ only | Python 3.12, macOS arm64 as observed, pinned MLM3_Challenges and EDMORE checkouts (below), Playwright Chromium, ONNX Runtime, RapidOCR, OpenCV, SciPy, NumPy, Pillow |
| Reproduces | The arithmetic of the reported scores | The runs themselves (`./run.sh SEED LEVEL NEW_OUTPUT_DIR`, starts three simulators) |
| Status | Verified in an isolated copy | Frozen bytes and inference checked on the original machine; fresh install and rerun **not** verified |

Pinned upstream revisions used for the local harness run: MLM3_Challenges `0a7f65703fac64aecfb36278433ff95fae12a05e` (organizer challenge and scorer), EDMORE `2a342b22cea61011ea6c7ad5dd7527786a9df6a1` (digital twins). Frozen detector weight SHA-256 `5125eed0b01283af46a0da09575e005286195a6e89f30dcd88dae0e14b98917f` (weight not included).

## Source availability and redistribution gaps

Status: full source exists locally in the owner's release folder but **nothing is published**; no public repository link is recorded. Before a public source release the owner should resolve:

1. **Detector weight licence.** The weight is a YOLO11s export made with Ultralytics 8.4.242 (AGPL-3.0 per its metadata). Redistribution needs AGPL-3.0 compliance and the corresponding model source. The training data and training script for the weight are not among the materials reviewed; the metadata keeps an upstream training-path string. Not bundled here for that reason.
2. **Upstream licences.** MLM3_Challenges and EDMORE are used unmodified through pinned checkouts. Their licences were not checked in this review; the simulator, scorer and specimens are not redistributed here.
3. **Runtime assets.** RapidOCR downloads default ONNX weights at runtime; the simulator data come from the upstream checkout.
4. **Dev-only hook.** `agent.py` imports a development oracle only when `GUI312_DEV` is set; that module is not part of the freeze. The official runs left it unset.
5. **Screenshots.** The one saved virtual-screen image used in the paper contains simulator output; clear its use before release. No screenshots are in this pack.
6. **Provenance still open.** Early swarm chronology, AI-tool credits and the pre-start baseline are owner items (see `ATTRIBUTION.md`).

## Files

| File | Role |
|---|---|
| `replay.py` | Verifies the rows file by SHA-256, recomputes every aggregate, prints PASS and scope |
| `evidence/rows.json` | 11 runs, 520 compact rows `[gui, layout_seed, window_x, window_y, task, score]` (actions 1/0, parse partial credit). Notes, error text, task arguments, timings, screenshots and paths omitted |
| `evidence/source-digests.json` | SHA-256 of the original saved logs, results and timings (not bundled) |
| `ATTRIBUTION.md` | Credits and open owner items |
| `SHA256SUMS.txt` | SHA-256 of every file in this folder except itself |

Check the folder: `shasum -a 256 -c SHA256SUMS.txt`.
