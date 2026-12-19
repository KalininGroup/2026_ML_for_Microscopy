# Roadmap

Subject: **1.8 segmentation quality without ground truth** (decided 2026-12-15, no fallback). See docs/SUBJECTS.md.
Lead: **max** (filled in at the freeze; no lead was named before)

## Area split
| area | folder | owner | scope |
|---|---|---|---|
| A | `src/hack/features/fibsem*.py` (`area_a/` stayed empty) | max | FIB-SEM 2D: pick the proofread label among 4 slots; the only scored part (hidden test set of 169 images) |
| B | `src/hack/features/` 3D modules (`area_b/` stayed empty) | sam (features, `geomean`), max (combiner, maps, review) | CryoET + placenta 3D: quality score per prediction, ranking per volume, error maps |

Both areas implement the same `score()` contract (CONTRACTS.md) so methods can move between them.
Deliverables: a quality score per prediction, a ranking per volume, error maps, and a review-prioritisation strategy.

## Phases (hours from kickoff)
- [x] H0-1 setup: repo, env on the remote machines, data downloaded, contracts, tasks T001-T010.
- [x] H1-3 explore and baseline: overview notebook, naive baseline end to end.
- [x] H3-mid iterate: each person in their area, sync every 2 h.
- [x] mid to end-4h robustness: replicates, thresholds, held-out data, figures (T015, T031, T033, T035, T037).
- [ ] last 4h freeze: figures, slides, README. Bug fixes only (T021: video done; README, summary, final run in progress).

## Sync log
| time | decision |
|---|---|
| 2026-12-15 | Subject 1.8 chosen, no fallback (T005). |
| 2026-12-16 | Organiser answers: no agreement or voting between predictions; ranking CSV per ROI (docs/ORGANISER_ANSWERS.md). Every score reads one image and one prediction only. |
| 2026-12-16 | Features are judged by the damage test, not by the GT; `evaluate.py` and the key are run once, at the end (tasks/PLAN.md). |
| 2026-12-16 | 3D side score: equal-weight geometric mean (`geomean`, T010, sam). |
| 2026-12-17 | Combiner trained on damaged copies (T013, T015, T031); defaults chosen by a rule written before the key and GT checks (T033): cryo-ET `combiner_v2`, placenta `equal_rank_v2`, FIB-SEM `combiner`. Key and GT read once, nothing changed after. |
| 2026-12-17 | Freeze: T010 closed (sam stops coding), T023 dropped (its organiser question was never sent), sam confirms that near ties and method disagreement are not agreement (T037). Video done; README rewritten for judges; project summary in docs/SUMMARY.md; frozen models shipped in `models/`; FIB-SEM data folder found by `data.csv` so a test set needs no key. |
