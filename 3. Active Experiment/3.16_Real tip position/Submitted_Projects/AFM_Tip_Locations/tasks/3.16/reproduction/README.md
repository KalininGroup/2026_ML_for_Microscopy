# 3.16 · Recorded-result replay (AFM tip localization confirmation & transfer failure)

**Scope:** Simulated-touch localization replays across two distinct frozen matchers kept strictly separate:
1. **Round 3 (`swarm316_v3`, freeze `b35cd23c192a0c38`):** Confirmation-touch trade-offs on paired searches (`200` polymer inside `R=2 µm`, `200` polymer outside `R=2 µm`, `120` repeating `refgrid` outside `R=2 µm`) plus fair-rival baselines (`smart` vs fixed `raster5`, `640` rows). Uses the forward map and backward trace of **one** polymer scan (`r = 0.992`, `27` unique targets) plus synthetic `refgrid`.
2. **Round 2 (`real2`, freeze `a619f79349589493130177fd4a0b2dabcf41fa35071fc230cd1e903e87fe10ea`):** Separate earlier matcher tested on Albert silicon development (`280` trials × `3` simulated noise levels `0.03 / 0.10 / 0.30 nm` = `840` rows) and one fresh polymer transfer region (`6` overlapping pairs = `1` physical region, `18` positive trials + `12` controls).

**Key results and preserved negatives:**
- **Repeated-feature risk (preserved):** On periodic/repeating features (`refgrid`) when the true tip lies outside `R = 2 µm`, false `"found"` declarations persist at **`93.3%` (`112/120`)** with `0` confirmations, **`75.0%` (`90/120`)** with `3` confirmations, and **`62.5%` (`75/120`)** even with `8` confirmations. Even inside `R = 2 µm`, `smart` on `refgrid` still makes `3.3%` (`4/120`) wrong declarations (`116/120` correct in `14.6` mean contacts vs fixed `raster5` `50/120` correct in `25.0` contacts).
- **Outside-search false declarations and V5 failure:** On polymer outside `R = 2 µm`, wrong declarations drop from `54.5%` (`109/200`) to `6.5%` (`13/200`) with `3` confirmations and `0.5%` (`1/200`) with `8`. Three confirmations miss the pre-registered `6.0%` cap (`13` vs `12` allowed -> **V5 FAIL**). Inside `R = 2 µm`, `3` vs `8` confirmations cost `16.7` vs `21.6` contacts (`14.5` vs `26.3 µm` travel) with `98.0%` vs `97.0%` correct (`1.0%` vs `0.0%` wrong). (A separate independent mismatched-map placebo reported in `REPORT3.md`, `N=100`, still declared found `50%` at `k=0` and `9%` at `k=3`.)
- **Round 2 polymer transfer failure (`Q3` and `Q4` FAIL):** While Albert development reached `273/280` (`97.5%`, `0` wrong, `23.1` contacts) at `0.10 nm` noise (collapsing to `15/280` silent at `0.30 nm` noise), the frozen Round 2 matcher failed on fresh polymer: **`1/18` correct**, **`8/18` confidently wrong**, **`7/18` silent**, `2/18` declared between thresholds (`30.4` mean contacts, `21.6 nm` median registration uncertainty), and **`3/12` false finds on controls** (`3/6` scrambled).
- **No hardware or force-curve validation:** All touches are simulated from stored scans. Round 2 and Round 3 use different matchers and thresholds; there is no evidence that Round 3 fixes Round 2 cross-scan polymer transfer.

## Offline check (no external data or third-party packages)

Requires Python 3.10+ (standard library only). Works from any working directory, including under `python3 -O`:

```sh
python3 -B replay.py
python3 -OB replay.py
```

`replay.py` verifies the SHA-256 digests of `safety_v3.csv` (`520` rows), `rivals_v3.csv` (`640` rows), and `transfer_r2.csv` (`870` rows), recalculates all Round 3 safety/V5/repeated-feature and fair-rival statistics and Round 2 Albert/polymer/control statistics directly from individual trial rows, and prints `PASS 3.16 ...`.

## Deeper rerun with authorized Nanosurf scans

Raw Nanosurf scans and `real_features.npz` stay outside this package (redistribution restricted). In isolated copies outside Git with authorized scans and Python 3.12+, `numpy`, `scipy`, `matplotlib`, `pytest`:

```sh
# Round 3 aggregation from saved results_v3.jsonl (or full rerun via run_v3.py):
python3 analyse_v3.py results_v3.jsonl

# Round 2 aggregation from saved trial JSONLs:
python3 recompute2.py
```

For the repo's separate synthetic smoke check (distinct from Round 2 and Round 3), run from the repository root:

```sh
python3 -B shared/nanosurf/t315_317_smoke.py
```

## Immutable original sources and SHA-256 digests

Compact public-safe CSV files strip raw scan filenames, touch coordinate traces, and raw maps (LF endings):

| File | Role | SHA-256 |
|---|---|---|
| `316/swarm316_v3/results_v3.jsonl` | Immutable Round 3 per-trial log (`6,420` rows) | `b63f92bfef24a1b82ac02756239f3f157ffff008cb7f98bf45d5854f1b1a4e0f` |
| `316/swarm316_v3/summary_v3.json` | Immutable Round 3 summary JSON | `8178929fe990139c0bbb588c8ac618a476457f0f0e1e4daa0c15389272202b8d` |
| `316/swarm316_v3/analyse_v3.py` | Existing Round 3 aggregator | `cd219848119f74ea0d472cffdcd3032a422712bd682a69a69354468c9fa518f6` |
| `316/real2/polymer_trials.jsonl` | Immutable Round 2 polymer & control log (`48` rows) | `9111b48d7948686d941f6d7bd9131d0652546e1935b60e90101ee27ae35fe878` |
| `316/real2/levels_prior25_trials.jsonl` | Immutable Round 2 Albert noise sweep (`840` rows) | `0b1e80dadec434549e485527f2849c2da346a12b805f23924d6204a2f407e035` |
| `316/real2/summary2.json` | Immutable Round 2 summary JSON | `6bd33e411d3188fc08471e6b9eb3f9a4a99f6ce4b0bffbf349b8d64a3040c91f` |
| `316/real2/recompute2.py` | Existing Round 2 aggregator | `3b171f872648723c490efee0e793a236851de7f4411cf312656cb182b2836a54` |
| `safety_v3.csv` | Compact Round 3 safety & `refgrid` rows (`520` rows, LF) | `41b798048d7b63c82e260cdcd0a76dfc826d082af1e16e49459a02f36c07b498` |
| `rivals_v3.csv` | Compact Round 3 `smart` vs `raster5` rows (`640` rows, LF) | `b394330703eb77ec6b07834703b663ee72eea3d6e16e0efe40d76ac714de1c42` |
| `transfer_r2.csv` | Compact Round 2 Albert & polymer rows (`870` rows, LF) | `0c12a5d4bd395edfaa2560d1328d48d9c5ee9a99d1d0a7aad738692ddfcd6f23` |

No raw scans, scan filenames, coordinate traces, live control code, fresh closed inputs, or local paths are included.
