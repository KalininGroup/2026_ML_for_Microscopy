# Results of the frozen-v4 tests (`V4_INSTRUMENT_PLAN.md`, committed before the runs)

## Test 1: the held-out specimen imaged by other microscopes

Arm C (recommended) and arm B (secondary), retrained with the v4 code and seeds 0–4
(`hprc/run_v4_instruments.slurm`, run folders in `../instrument_runs/`, analysis
`instruments_v4.py`). In each fold the fold's final models measured every acquisition
group of the held-out specimen: 125 groups from Helios G4 PFIB CXe, Zeiss Gemini, VEGA3
XMH and Helios NanoLab at 5 and 20 kV. None of these images was used for training,
calibration or selection.

**The rerun reproduces v4 on the starter crops** (arm C, `rerun_decision/`): BSE low +
SE low 5.4 pp (v4: 5.7), all four views 5.0 (5.0); stop rule at 10 pp accepts 5 of 12
with no wrong stop (v4: 5, none wrong), at 7.5 pp 4 of 12 with none wrong (v4: 3).

**New microscopes, starter crop of each region (primary set, 125 groups):**

| | Arm C | Arm B |
|---|---:|---:|
| MAE, BSE low | 21.8 | 12.6 |
| MAE, BSE low + SE low | 7.9 | 9.8 |
| MAE, all four views | 6.6 | 8.9 |
| Stop rule at 10 pp: accepted / wrong | 47 / 11 | 61 / 8 |
| Share of accepted within 10 pp | **0.77** | **0.87** |
| Stop rule at 7.5 pp: accepted / wrong | 19 / 4 | 52 / 5 |
| Stop rule at 5 pp: accepted / wrong | 3 / 3 | 0 / 0 |
| Spearman, seed spread vs error | 0.50 | 0.69 |

**Criterion (fixed in advance): at least 80 % of accepted groups within 10 pp. Arm C
fails it (77 %); arm B passes (87 %).** Full frames (secondary set) give the same
picture (C 74 %, B 84 %).

Per microscope at 10 pp (arm C, accepted / wrong): Helios G4 PFIB 16 / 2, Helios
NanoLab at 5 and 20 kV 12 / 1, VEGA3 4 / 1, **Zeiss Gemini 15 / 7**.

**Why it fails.** The seven worst wrong stops of arm C (errors 56–78 pp) are BSE low
alone on an unfamiliar microscope, where all five seeds agree on an all-or-nothing
mask (about 99 % carbide on the Zeiss Gemini). Their spread sits at its floor, so the
error model trusts them. Seed spread cannot see an error that every seed shares; this
is the same blind spot as the specimen bias, now caused by the instrument. Arm B fails
the same way less often (about 0 % carbide on three VEGA3 groups).

**Response (post-hoc, reported as such).** v5 (`V5_PLAN.md`, amendment) adds a
plausibility guard: an accepted estimate below 2 % or above 98 % carbide is turned into
an abstention, because no region of this alloy is free of carbide or all carbide. On arm
C at 10 pp it turns 47 accepted / 11 wrong into 41 / 5 (88 % within). It was designed
after seeing this test, so it needs new instruments to confirm.

## Test 2: does a realistic acquisition overhead change any decision?

Cost of an image = dwell × 1,048,576 px + o seconds per image (the dataset records only
dwell; true frame time is not available). v4 C ensemble on the starter crops, λ = 0.01
(`cost_sensitivity_v4.py`, `../cost_sensitivity/`).

| Overhead per image | 10 pp: accepted / wrong | 7.5 pp | 5 pp | Mean time per region | Decisions changed (of 12, at 10 pp) |
|---:|---|---|---|---:|---:|
| 0 s | 5 / 0 | 3 / 0 | 0 / 0 | 0.7 s | – |
| 0.5 s | 5 / 0 | 3 / 0 | 0 / 0 | 1.5 s | 0 |
| 1 s | 5 / 0 | 3 / 0 | 0 / 0 | 2.3 s | 0 |
| 2 s | 4 / 0 | 4 / 0 | 0 / 0 | 7.8 s | 4 |
| 5 s | 4 / 0 | 4 / 0 | 0 / 0 | 18.5 s | 6 |
| 10 s | 4 / 0 | 4 / 0 | 0 / 0 | 31.8 s | 7 |

**No wrong stop at any overhead.** Up to 1 s per image nothing changes. With larger
overheads every image costs more in absolute terms, so a high-dwell image becomes
relatively cheaper and the planner buys SE high more often; at 10 pp one region moves
from accept to abstain.
