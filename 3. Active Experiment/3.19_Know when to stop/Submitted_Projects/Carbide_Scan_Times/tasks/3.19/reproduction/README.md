# 3.19 · When to stop SEM imaging · reproduction package

<!-- release-reference -->
[Matched implementation on this revision](../solutions/frane-release/) · [Original source](https://github.com/pitfa19/mic-hackathon-3/tree/8884e4ff550541702a32f940514c6fdf3c54ba35/tasks/3.19-frane/solutions/frane) · [Offline evidence check](replay.py)

**What this reproduces.** The recorded decision test of Frane's disagreement rule, recomputed from saved per-pair rows. **Saved predictions only: no model is trained or loaded, no image is read, no blind or official data is used.** The 124 pairs are unused BSE quick/slow pairs of the **same 12 regions** (3 specimens of one alloy) that were used for earlier development, so nothing here says anything about new specimens or alloys.

## Headline (recomputed by `replay.py`)

| Policy (124 pairs) | Answered | Mean error | Wrong (error > 5 pp) | Mean cost |
|---|---:|---:|---:|---:|
| Training mean, no image (baseline) | 124 | 14.17 pp | 124 / 124 | 0 |
| Always quick (baseline) | 124 | 5.12 pp | 37 / 124 | 0.80 M µs |
| Random, same counts as the rule (expectation, baseline) | 93 | 4.78 pp | 25.9 / 93 | 4.96 M µs |
| *Post hoc:* slow at 5 kV, quick otherwise | 124 | 3.18 pp | 24 / 124 | 4.90 M µs |
| **Rule (disagreement of four U-Nets)** | **93 (75 %)** | **3.32 pp** | **17 / 93 (18.3 %)** | **5.11 M µs** |
| Always slow | 124 | 2.83 pp | 21 / 124 | 12.26 M µs |

**Safety failed.** **17 of 93 accepted answers (18.3 %, 17/124 = 13.7 % of all pairs) are more than 5 pp off;** 12 of those 17 are at 5 kV (12 of the 33 accepted there). The rule used 45 slow scans and refused 31 pairs (helped 20, wasted 21, hurt 4; refusals 18 unneeded, 13 needed). By specimen the rule answers 12/42 (AsCast), 42/42 (Q980_0h_WC), 39/40 (Q980_9h_AC) with 4, 6 and 7 wrong accepts. The post hoc 5 kV baseline matches the rule on error and cost and answers every pair; the rule's only edge is that it abstains.

**Row C excluded.** The table in the solver README also lists a "fixed alarm" familiarity variant (C). Its threshold used errors on the held-out steel, so this package neither reads nor reports it. Variant F is identical to the rule here.

**Recorded, not recomputed:** wrong-share 95 % interval 0.092–0.286 and region-exchange p = 0.037 are read from the frozen `summary.json` (12 regions only, sensitive to how specimens are grouped; no significance claim). A reviewer's within-state exchange p-values were not reproduced.

**Separate block, never pooled with the above.** A retrospective single-low-BSE-image comparison on the 12 known regions (main's `research/stability_1217.py`, no fitting): mean of four networks 2.397 pp with 1 wrong over 5 pp, stability-weighted 2.168 pp with 0 wrong. Largest weighted error 4.933 pp; removing AsCast Detail Nital (one of the 12) reverses the mean advantage (`replay.py` checks both). Agreement across zooms cannot rule out shared bias. Credit: the stability check is Fabijan's (`research/stability_1217.py` on `main`); the underlying readings are Frane's. Keep it as a retrospective sensitivity check, not a primary result or independent validation. The rule form and 5 pp threshold of this task were chosen after seeing those 12 errors, so it is retrospective and not pre-registered.

## Run offline (seconds)

Python 3.10 or later, standard library only, any working directory:

```sh
python3 -I -B -O replay.py
```

(Give the full path if you are elsewhere.) It checks SHA-256 of all 18 shipped files (`sources/`, `evidence/`, `SOLVER_PIN.json`, `verify_solver.py`) and rejects extra, missing or altered files, rebuilds `evidence/*.csv` from the original sources, recomputes every number above from `decision_trace_124.csv` and the 12-region prediction files, and ends with `PASS task 3.19: 18 shipped files verified, 124 pairs and 12 regions recomputed.` Any mismatch prints `FAIL ...` and exits 1, also under `-O`. It writes nothing.

## What is shipped

- `sources/frane-8884e4f/` original files from branch `frane` of the public repository at the pinned commit (`tasks/3.19-frane/solutions/frane/`): the 124-pair decision trace, frozen `summary.json`, `per_specimen_macro.csv`, `failure_diagnostics.json`, `PLAN_sha1.txt`, the solver `README.md`, `audit.py`, `reproduce.py`, `requirements.txt`.
- `sources/main-4c8fc35/` from `main`: `research/stability_1217.py` and its inputs `out/res_gpu0.json`, `out/res_gpu1.json`, `selection.csv` (task 3.19 solutions).
- `evidence/` compact tables derived from those: `policies_124.csv`, `rule_by_specimen.csv`, `stability_12_regions.csv`.
- Definitions: wrong = accepted answer more than 5 pp from the reference carbide share; rule cost = quick cost plus the extra slow cost when upgraded; random = the rule's counts (accepted-quick, accepted-after-slow, 45 slow scans) placed at random, exact expectation.

## Deeper: the pinned clean solver

```sh
git clone https://github.com/pitfa19/mic-hackathon-3 && cd mic-hackathon-3
git checkout 8884e4ff550541702a32f940514c6fdf3c54ba35
mkdir -p ../solver && git archive HEAD tasks/3.19-frane/solutions/frane | tar -x -C ../solver
python3 verify_solver.py ../solver/tasks/3.19-frane/solutions/frane     # this package's verify_solver.py, 30 files
cd ../solver/tasks/3.19-frane/solutions/frane
python3 -m pip install -r requirements.txt && python3 reproduce.py     # or: uv run reproduce.py
```

The solver's `reproduce.py` verifies the frozen plan hash, replays the 124 and 12 pairs from its saved network outputs (`full_test/results/per_image.json` and `summary.json`), rewrites its audit files in place and asserts the same table (about a second; needs NumPy, SciPy and Matplotlib). It does not retrain. Run it in the extracted copy, not in this folder. Checked on 18 Dec in a fresh extraction with `uv run reproduce.py`: it prints `Overall Q1 safety verdict: FAILED` with 18.3 % wrong accepts (95 % interval 9.2–28.6 %). Its table also prints variants F and C; **ignore C** (excluded above). The audit files it rewrites came out byte-identical to the pinned ones (`verify_solver.py` still passes afterwards). Retraining and new predictions need the public HCCI SEM dataset (Zenodo 21931379, 4.3 GB, CC BY 4.0), a GPU and the solver's `full_test/test/run.py` (and `kaggle/run.py` for the development run); that is a new experiment, not a replay.

## Limitations (as recorded)

- Only 12 regions (3 specimens, one alloy; states × scale × etchant); the same regions were used before, with new microscopes and voltages. No claim for new specimens.
- The disagreement gate is unstable (slopes differ 12.9× between specimens, fitted on 16 inner points); 30 of 31 refusals fall on AsCast.
- Networks can agree and be wrong: three 5 kV overviews have low disagreement but errors of 20–26 pp.
- The slow-at-5-kV rule and the SE-detector idea were found after seeing results (post hoc).
- Coverage-weighted and per-specimen averages differ (per-specimen mean of 3: 21.9 % wrong of accepted).
- Cost is dwell time in microseconds as recorded, not wall-clock time. No microscope was used.
