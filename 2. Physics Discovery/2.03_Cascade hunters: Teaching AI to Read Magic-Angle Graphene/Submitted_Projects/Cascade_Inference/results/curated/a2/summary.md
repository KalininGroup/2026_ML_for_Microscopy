# Curated Aggregate Results — A2 (Weighted Multi-Template Inference)

## Provenance & Protocol Verification
- **Locked revision (all 9 tuning looks):** `ae02e0cf915390ed398eed40c1a4f2312de8e6ab`
- **Dataset revision:** `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc` | **Protocol:** `cascade-v1`
- **Lock SHA-256:** `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`
- **Tuning `inputs_sha256` (verified identical across all 9 looks):** `569d37a653917bd676c31f2b5f4895a5279fcad6bc567e3b4935370b19f44286`
- **Look count:** `9 / 9` predeclared looks complete (below repository cap of 10). **Missing work:** None.
- **Population separation:** Tuning (`tune`, $n=60$) and reserved training diagnostics (`training(480..719)`, $n=240$) are strictly separated below. No dev, holdout, real, or blind data accessed.

## 1. Canonical Tuning Matrix (`tune`, $n = 60$, 20 per level)

Note: One hard tuning case changes $S$ by `2.50 pp`. Canonical tuning runner exposes aggregates only, so paired bootstrap intervals on tuning are **unavailable** (requested for lead confirmation on the 240-map frozen holdout).

| Look | Spec | Run ID | Easy Near (Ex) | Med Near (Ex) | Hard Near (Ex) | Weighted $S$ | $\Delta S$ vs Base | Pooled Ex | Pooled Near | $|\Delta\theta|$ (deg) | $|\Delta\epsilon|$ | Cov $2\sigma$ | Pred (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `baseline/official` | `20261217T084414Z-44ddd7a0f46e421188e54c8269a2ab84` | 1.00 (17) | 1.00 (16) | 0.65 (12) | **0.8250** | +0.00 pp | 45/60 | 53/60 | 0.00800 | 0.0167 | - | 6.95 |
| 2 | `a2/window5` | `20261217T084438Z-e04f418d851a4b3d862a26645ec04f0f` | 1.00 (16) | 1.00 (11) | 0.70 (10) | **0.8500** | +2.50 pp | 37/60 | 54/60 | 0.00933 | 0.1000 | 0.950 | 6.98 |
| 3 | `a2/uniform5` | `20261217T084459Z-32025b3f949f48fea1edb88236c76d1f` | 0.90 (4) | 0.70 (1) | 0.60 (1) | **0.6833** | -14.17 pp | 6/60 | 44/60 | 0.01623 | 0.3783 | - | 6.93 |
| 4 | `a2/proportional5` | `20261217T084511Z-06add6de9a874b9fa4423b84ee9827df` | 0.90 (0) | 0.70 (0) | 0.60 (0) | **0.6833** | -14.17 pp | 0/60 | 44/60 | 0.01613 | 0.3689 | - | 6.86 |
| 5 | `a2/vote5` | `20261217T084523Z-b385bf5788624e08ad0e8e6f919992a1` | 1.00 (0) | 1.00 (1) | 0.65 (0) | **0.8250** | +0.00 pp | 1/60 | 53/60 | 0.00909 | 0.0926 | 0.917 | 8.16 |
| 6 | `a2/window2` | `20261217T084538Z-0a78983506c24d929b1657690801809b` | 1.00 (18) | 1.00 (16) | 0.70 (12) | **0.8500** | +2.50 pp | 46/60 | 54/60 | 0.00733 | 0.0167 | 0.950 | 7.66 |
| 7 | `a2/window3` | `20261217T084551Z-2af643bc00d946389fe8bf06f00f6eea` | 1.00 (17) | 1.00 (16) | 0.70 (12) | **0.8500** | +2.50 pp | 45/60 | 54/60 | 0.00733 | 0.0167 | 0.950 | 7.89 |
| 8 | `a2/window86` | `20261217T084605Z-d322ee2d0eee4533bea395f7bd759618` | 1.00 (12) | 1.00 (7) | 0.70 (3) | **0.8500** | +2.50 pp | 22/60 | 54/60 | 0.01200 | 0.2333 | 0.983 | 8.03 |
| 9 | `a2/profile5` | `20261217T084620Z-c9d9126611854140b375b472f1e52885` | 1.00 (16) | 1.00 (11) | 0.70 (10) | **0.8500** | +2.50 pp | 37/60 | 54/60 | 0.00933 | 0.1000 | 0.967 | 8.51 |

## 2. Primary H1 Contrast & Deterministic Selection Decision
- **Primary H1 contrast (`a2/window5` vs `baseline/official`):** Tuning $S = 0.8500$ vs $0.8250$ (`+2.50 pp`, 1 hard case; exact hits `37/60` vs `45/60`, `-8`; $|\Delta\theta|$ `0.00933` vs `0.00800` deg; $|\Delta\epsilon|$ `0.1000` vs `0.0167`). Reserved diagnostics (`480..719`, $n=240$): `+1.87 pp`, 95% stratified paired bootstrap CI `[-1.04, +5.00] pp` (triple-clustered CI `[-1.10, +5.32] pp`), exact hits `144/240` vs `177/240` (`-33`).
- **Deterministic tuning ranking** (by highest $S$, then pooled exact count, then hard near count, then earlier look):
  1. **`a2/window2`** — $S = 0.8500$ (`+2.50 pp`), exact `46/60` (+1 vs baseline), hard near `14/20`, $|\Delta\theta| = 0.00733^\circ$, $|\Delta\epsilon| = 0.0167$, Look 6
  2. `a2/window3` — $S = 0.8500$ (`+2.50 pp`), exact `45/60`, hard near `14/20`, Look 7
  3. `a2/window5` — $S = 0.8500$ (`+2.50 pp`), exact `37/60`, hard near `14/20`, Look 2
  4. `a2/profile5` — $S = 0.8500$ (`+2.50 pp`), exact `37/60`, hard near `14/20`, Look 9
  5. `a2/window86` — $S = 0.8500$ (`+2.50 pp`), exact `22/60`, hard near `14/20`, Look 8
  6. `a2/vote5` — $S = 0.8250$ (`+0.00 pp`, does not exceed baseline), exact `1/60`, hard near `13/20`, Look 5
  7. `a2/uniform5` — $S = 0.6833$ (`-14.17 pp`), exact `6/60`, hard near `12/20`, Look 3
  8. `a2/proportional5` — $S = 0.6833$ (`-14.17 pp`), exact `0/60`, hard near `12/20`, Look 4
- **Recommended finalist:** **`a2/window2`** (run `20261217T084538Z-0a78983506c24d929b1657690801809b`) strictly exceeds baseline on tuning $S$ and wins the predeclared exact-hit tie-break without exact-hit sacrifice or MAE increase. **Explicit caveat:** `a2/window2` differs from H1 (`a2/window5`), is exploratory until independently confirmed on the lead's 240-map frozen holdout, and showed only `+0.62 pp [0.00, +1.88]` on reserved `480..719` (`+0.42 pp` on fit `0..479`).

## 3. Reserved Training Diagnostics (`training(480..719)`, $n = 240$, 80/level, 82/86 triples)

Paired stratified within-level bootstrap: seed `20261217`, `10,000` repetitions, 16 predeclared contrasts. Run ID: `ffc969f17432455ab24ece45750d55a1`.

| Variant | Easy Near | Med Near | Hard Near | Weighted $S$ | Paired $\Delta S$ vs Base (95% CI, pp) | Pooled Exact | Off-Grid | Cov-Pres Shifts (W/L) | Truth-Trade Shifts (W/L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.975 | 0.925 | 0.738 | 0.8396 | 0.00 (ref) | 177/240 | 0/240 | - | - |
| `window5` | 0.975 | 0.925 | 0.775 | 0.8583 | +1.87 [-1.04, +5.00] | 144/240 | 0/240 | 27 (2/0) | 29 (3/2) |
| `uniform5` | 0.750 | 0.750 | 0.550 | 0.6500 | -18.96 [-25.42, -12.71] | 20/240 | 185/240 | 29 (0/0) | 191 (4/51) |
| `proportional5` | 0.750 | 0.750 | 0.550 | 0.6500 | -18.96 [-25.42, -12.71] | 0/240 | 240/240 | 21 (0/0) | 219 (4/55) |
| `vote5` | 0.963 | 0.912 | 0.713 | 0.8208 | -1.88 [-5.63, +1.87] | 7/240 | 233/240 | 52 (0/0) | 181 (2/10) |
| `window2` | 0.975 | 0.925 | 0.750 | 0.8458 | +0.62 [+0.00, +1.88] | 172/240 | 0/240 | 0 (0/0) | 8 (1/0) |
| `window3` | 0.975 | 0.938 | 0.750 | 0.8500 | +1.04 [-1.87, +3.96] | 156/240 | 0/240 | 15 (1/0) | 22 (3/2) |
| `window86` | 0.975 | 0.925 | 0.800 | 0.8708 | +3.12 [-0.00, +6.67] | 81/240 | 0/240 | 101 (4/0) | 44 (3/2) |
| `profile5` | 0.975 | 0.925 | 0.775 | 0.8583 | +1.87 [-1.04, +5.00] | 144/240 | 0/240 | 27 (2/0) | 29 (3/2) |
| `uwindow5` | 0.800 | 0.812 | 0.662 | 0.7354 | -10.42 [-15.62, -5.42] | 116/240 | 0/240 | 27 (2/0) | 54 (2/33) |
| `window5_eqratio` | 0.975 | 0.938 | 0.738 | 0.8438 | +0.42 [-2.08, +2.92] | 143/240 | 0/240 | 28 (2/0) | 27 (1/2) |
| `vote5_eqratio` | 0.963 | 0.925 | 0.688 | 0.8125 | -2.71 (ctrl) | 8/240 | 232/240 | 52 (0/0) | 180 (1/10) |

## 4. H2 Mechanism Contrasts (Reserved `480..719` Paired Bootstrap & Tuning Aggregates)

| Contrast | Mechanism Tested | Tuning $\Delta S$ (pp, no CI) | Reserved `480..719` $\Delta S$ (95% CI, pp) |
|---|---|---:|---:|
| `vote5 - uniform5` | Gap weighting at fixed K=5 (voting) | +14.17 pp | +17.08 pp `[+11.88, +22.50]` |
| `proportional5 - uniform5` | Literal max(r,0) vs uniform at fixed K=5 | +0.00 pp | +0.00 pp `[+0.00, +0.00]` |
| `window5 - vote5` | Joint box utility vs conditional-mean voting (fixed weights) | +2.50 pp | +3.75 pp `[+1.25, +6.87]` |
| `window5 - uwindow5` | Gap weighting at fixed K=5 (joint utility; train-only ctrl) | N/A (train ctrl) | +12.29 pp `[+8.12, +16.88]` |
| `window5 - window5_eqratio` | Unequal 20/42/24 ratio prior sensitivity (train-only ctrl) | N/A (train ctrl) | +1.46 pp `[-0.62, +3.75]` |
| `profile5 - window5` | Profiled Gaussian vs linear correlation score family | +0.00 pp | +0.00 pp `[-1.87, +1.87]` |
