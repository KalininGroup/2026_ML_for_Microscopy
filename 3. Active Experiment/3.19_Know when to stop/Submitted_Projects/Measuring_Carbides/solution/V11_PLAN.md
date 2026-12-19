# v11 plan: improve v4 arm B

Written before any v11 run or number. Post-hoc like v2–v10.

## Why B

v4 B (ResNet-50 U-Net, ImageNet → MicroNet weights, no shift pack) has the lowest
BSE-low error of any arm and accepted the most held-out regions at 10 pp, but alone it
stops wrongly on other microscopes (8 of 61 accepts at 10 pp in the v4 test), and v7
showed the error is a bias shared by its seeds, not seed noise. B retrains bit-identically
(v8), so every reading below is paired with the same B models.

## Candidates (5 seeds each, the v4 decision layer, λ = 0.01)

| Candidate | What changes | Runs |
|---|---|---|
| **v4 B** (reference) | nothing | `results_v4/instrument_runs/inst_v4B_s0–4` |
| **B-shift** | B with the shift pack (RandConv on each view, 0.5–2× scale jitter): the one cell of v4's weights × shift-pack design never run | new: `hprc/run_v11_bshift.slurm`, seeds 0–9 |
| **B-BN16** | B read with test-time BatchNorm adaptation, prior 16 (v8) | `results_v8/runs/v8bn_B_s*`, `fraction_bn16` |
| **B-soft** | B read as mean(p) (v10) | `results_v10/runs/v10soft_B_s*`, `fraction_soft` |

Selection: the training-row loss of v6–v10 (1 per wrong stop, 0.2 per abstention, three
tolerances, fitted on the other training specimen). The lowest wins; it must beat v4 B by
more than 0.2, otherwise v4 B stays.

## Tests (held-out labels only score)

Held-out 12 regions and the other-microscope test (crop variant, 125), 5 / 7.5 / 10 pp,
and fixed-view-set MAE. Replication: seeds 5–9 of the same candidates (B: the v6 fresh
runs), nothing re-selected.

## When does the pick improve B

If, on the held-out regions, the other microscopes and the replication, it makes no more
wrong stops than v4 B at every tolerance, fewer on the other microscopes in total (main
test), and accepts at least as many held-out regions in total (main test).

## Secondary: does B-shift help the pool (fixed now, reported whatever the outcome)

**pool-Bshift**: the v5 pool with arm B's five runs replaced by B-shift's (C, D, E, F
unchanged). It replaces the v5 pool only under the v6–v10 rule: no more wrong stops than
the v5 pool at every tolerance on the held-out regions, the other microscopes and the
replication (B-shift and E seeds 5–9), and more held-out accepts in total.

Cutoff: 16:30 CST. Code: `hprc/run_v11_bshift.slurm`, `combine_v11.py`; outputs in
`results_v11/`.
