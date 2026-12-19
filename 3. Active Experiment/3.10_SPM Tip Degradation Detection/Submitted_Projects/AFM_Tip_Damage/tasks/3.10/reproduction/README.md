# 3.10 · Detect probe wear during scanning · reproduction package

<!-- release-reference -->
[Measured implementation and run instructions](https://github.com/pitfa19/mic-hackathon-3/tree/8884e4ff550541702a32f940514c6fdf3c54ba35/tasks/3.10-frane/solutions/frane) · [Offline evidence check](replay.py)

**What this reproduces.** The recorded results of Frane's frozen **v2** tip-wear detector, recomputed from saved per-scan rows, kept apart from two later, different things. **Saved results only: nothing here runs the detector, the organisers' harness or any blind scan.** The damage is **simulated** (organisers' simulator). The blind-test score is unknown.

The package has three blocks that are **never pooled**:

| Block | What it is | Status |
|---|---|---|
| 1 | **Frozen v2**, scored once on the 50 public validation scans | The original result |
| 2 | Retrospective research checks (matched synthetic comparison, review 119, and seven earlier audits) | Compare *research methods*, not the frozen adapter. **Hold all proposed detector changes; keep frozen v2** |
| 3 | Later reconstruction (radius and surface outputs), 600 separate simulations | Local, unreleased package. No claim for the original v2 output |

## Block 1 · frozen v2 (recomputed by `replay.py`)

| 50 public validation scans (10 clean, 40 damaged) | Valid / early / missed | Clean alarms | Mean delay, all 40 | Median | Macro-F1 (type) |
|---|---:|---:|---:|---:|---:|
| **Frozen v2**, official threshold 0.5036087936832458 | **35 / 2 / 3** | 1/10 | 74.45 lines | 3 | 0.8198 |
| Frozen v2, strict threshold | 35 / 2 / 3 | 1/10 | 72.925 lines | 3 | 0.8198 |
| Organisers' baseline detector (baseline) | 16 / 1 / 23 | 1/10 | 283.175 lines | 184 (recorded) | 0.2514 |

Mean delay over the 35 valid alarms only: 28.6 lines. Paired mean delay difference to the baseline: −208.725 lines. The baseline's valid/early/missed counts and median are read from the saved `baseline.json` summary; its mean delay, macro-F1 and the paired difference are recomputed from rows.

`replay.py` also checks that the SHA-256 of every file listed in the saved `freeze.json` (the detector source and both model files) equals the digest in `SOLVER_PIN.json` for the pinned public commit, so the frozen v2 is exactly that public code.

**Limits of block 1.** The clean alarm rate (10 %, one of ten scans) is above the 5 % target, and ten clean scans allow rates up to about 44 %. 20 of the 50 scans were used in older repository work. One checkpoint was chosen from several using public training scans. Training data is simulator output only; whether that is allowed was an open question to the organisers (asked 17 Dec). Robustness rows made after the final result (one-line glitches of 2 nm alarm on 64 of 120 clean scans; the median of 3 lines needs an abrupt onset) are documented in the solver README and are not recomputed here.

## Block 2 · retrospective research checks (held)

Matched synthetic force replay, review 119: causal and persistent methods both had **0/60 clean alarms** (exact one-sided 95 % upper bound **4.8703 %**, recomputed), detected 7 of 8 doubles, and both failed the strict double-tip conditions. Mean and median penalty went from 46 and 5 to 47.0625 and 9 lines. It compares two research methods with each other and does **not** test the frozen adapter. The seven earlier audits (`0224` … `0539`) are printed from their saved `finding` text, one per panel, with their own limits (for example 7/60 clean alarms with a 20.80 % bound, or one premature call dominating a penalty). Different panels are not pooled and no improvement over v2 at matched clean alarms or delay is established. Audits were recorded by Fabijan.

## Block 3 · later reconstruction (separate)

On 600 separate simulations: radius error gain **1.510 nm** (recorded 95 % interval 1.136–1.895, n = 240) and surface error gain **0.996 nm** (0.773–1.241, n = 480), with alarms identical on 600/600 scans and the type macro-F1 unchanged (0.859). The file (`sources/local-reconstruction/final.json`) comes from a local package that is not in the public repository and whose weights and scope are still to be confirmed by the owner. The gains are checked arithmetically; intervals are recorded, not recomputed.

## Run offline (seconds)

Python 3.10 or later, standard library only, any working directory:

```sh
python3 -I -B -O replay.py
```

(Use the full path to `replay.py` if you are elsewhere.) It verifies SHA-256 of all 17 shipped files, rejects extra, missing or altered files, rebuilds `evidence/*.csv` from the original sources, recomputes the numbers above and ends with `PASS task 3.10: 17 shipped files verified.` Any mismatch prints `FAIL ...` and exits 1, also under `-O`. It writes nothing.

## What is shipped

- `sources/frane-8884e4f/` original files from branch `frane` of the public repository at the pinned commit: `results/final_scores.json` (per-scan rows), `baseline.json`, `freeze.json` (under `tasks/3.10-frane/solutions/frane/`) and the eight audit records `research/zou47-audit-NNNN.json`.
- `sources/local-reconstruction/final.json` block 3 only; `sources/pin/SOLVER_PIN.json` copy of the solver pin.
- `evidence/` compact tables: `v2_validation_50_scans.csv` (both thresholds), `baseline_paired_40.csv`.
- Excluded on purpose: raw scans, model weights, organiser code, blind-test files and predictions.

## Deeper: the pinned clean solver

```sh
git clone https://github.com/pitfa19/mic-hackathon-3 && cd mic-hackathon-3
git checkout 8884e4ff550541702a32f940514c6fdf3c54ba35
mkdir -p ../solver && git archive HEAD tasks/3.10-frane/solutions/frane | tar -x -C ../solver
python3 verify_solver.py ../solver/tasks/3.10-frane/solutions/frane     # this package's verify_solver.py, 32 files
cd ../solver/tasks/3.10-frane/solutions/frane
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # numpy, scipy, torch, matplotlib, pinned
python3 reproduce.py                       # rebuilds every number and figure from results/ (seconds, no data download)
python3 -m unittest discover -s tests      # includes the causality test
```

Applying the detector to new scans (`run_alarm.py FOLDER`) needs scans in the organisers' public `.npz` layout and is a new run, not a replay. Regenerating the training data needs the organisers' simulator, which is not shipped.

## Limitations (summary)

Simulated damage only; 50 scans, 10 clean; clean alarm rate above target; part of the validation scans previously seen; threshold and checkpoint chosen with public training data; no real-tip test; blind score unknown; blocks 2 and 3 do not support replacing v2.
