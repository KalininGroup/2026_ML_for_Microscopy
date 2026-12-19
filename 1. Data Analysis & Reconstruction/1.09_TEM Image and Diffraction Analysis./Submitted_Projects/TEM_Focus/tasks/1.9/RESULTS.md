# 1.9 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

82.7 → 84.8 combined on 64 locally simulated cases. All 92 organizer cases remain unscored. On the held-out synthetic set s1 (160 cases) Lovro’s combined fitter scores 94.2 against 92.8 for the bias-corrected reference.

Quadratic peak refinement raised diffraction from 81.7 to 85.9 with optics fixed at 83.6. One noise-free gold pattern explains most of the gain. Three of six geometry averages worsened. Lovro reports stronger optics on separate synthetic panels. By dose on s1 the combination gains +1.7 at 50, 0.0 at 200, −0.6 at 1000 e/px and +4.4 noise-free, only through fewer failures. Lovro’s fitter alone scores 92.0, below the corrected reference, so its lead on s0 was partly tuned. The +1.1 nm bias correction carries most of the gain (+4.1). Synthetic replay reduced focus error from 1.242 to 0.267 nm across 144 groups. With at most one corrupted sector the robust baseline won. A separate refit improved 0.293 to 0.221 nm. Independent local replay (synthetic diagnostic). Focus error improved by a factor of 1.063. A fresh charge recovered the missing second-panel control after timeout 855. Independent synthetic check. Spectral fitting reduced error from 0.23492 to 0.20352 nm against refitting. It lost on 61 groups. Independent synthetic check. Decay fitting reduced average error from 0.20650 to 0.20459 nm. The paired interval included zero, and clean focus regressed. Independent synthetic check. Regularized decay averaged 0.224089 nm versus 0.224110 for free decay. The gain interval included zero and both clean conditions worsened. Independent synthetic check. Masking lowered mean error from 0.210175 to 0.201321 nm versus decay. Clean focus and deep errors rose by 0.000453 and 0.000066 nm, failing both checks. Independent synthetic replay. Excision preserved all 36 clean estimates but averaged 0.214799 nm error versus 0.214787 for heldout. The paired interval includes a tie. The recovered development output lacks its runtime pilot digest. Synthetic replay. Partial masking averaged 0.209308 nm error against 0.200752 for heldout and 0.200785 for excision. Both hard masks also won on three contaminated sectors. Synthetic replay. Three-sector error was 0.229220 nm versus 0.229120 for excision and 0.228760 for heldout. All 41 untriggered estimates matched decay. Alternate averaged 0.199105 nm versus 0.197835 for heldout. Both clean depths regressed despite disjoint fitting and test bins.

No independent review in this snapshot.

## Sources for this handover

[Baseline](../../tasks/1.9/baseline) · [Solutions](../../tasks/1.9/solutions) · [Results](../../tasks/1.9/results) · [Research](../../tasks/1.9/research) · [Lovro](../../tasks/1.9/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

- [shared/temview/BASELINE.md](../../shared/temview/BASELINE.md)
- [tasks/1.9/baseline/scripts/c3_local.py](../../tasks/1.9/baseline/scripts/c3_local.py)
- [tasks/1.9/research/experiments/1.9.md](../../tasks/1.9/research/experiments/1.9.md)
- [tasks/1.9/research/methods/1.9.md](../../tasks/1.9/research/methods/1.9.md)
- [tasks/1.9/solutions/lovro/compare_fitters.py](../../tasks/1.9/solutions/lovro/compare_fitters.py)
- [tasks/1.9/research/zou47-audit-0158.json](../../tasks/1.9/research/zou47-audit-0158.json)
- [tasks/1.9/research/zou47-audit-0235.json](../../tasks/1.9/research/zou47-audit-0235.json)
- [tasks/1.9/research/zou47-audit-0251.json](../../tasks/1.9/research/zou47-audit-0251.json)
- [tasks/1.9/research/zou47-audit-0316.json](../../tasks/1.9/research/zou47-audit-0316.json)
- [tasks/1.9/research/zou47-audit-0328.json](../../tasks/1.9/research/zou47-audit-0328.json)
- [tasks/1.9/research/zou47-audit-0357.json](../../tasks/1.9/research/zou47-audit-0357.json)
- [tasks/1.9/research/zou47-audit-0425.json](../../tasks/1.9/research/zou47-audit-0425.json)
- [tasks/1.9/research/zou47-audit-0500.json](../../tasks/1.9/research/zou47-audit-0500.json)
- [tasks/1.9/research/zou47-audit-0534.json](../../tasks/1.9/research/zou47-audit-0534.json)
- [tasks/1.9/research/zou47-audit-0629.json](../../tasks/1.9/research/zou47-audit-0629.json)

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 1 | [Experiment](../../tasks/1.9/research/experiments/1.9.md) | [Ideas](../../tasks/1.9/research/ideas/1.9.md) · [Methods](../../tasks/1.9/research/methods/1.9.md) · [Papers](../../tasks/1.9/research/papers/1.9.md) · [Plans](../../tasks/1.9/research/plans/1.9.md) |

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
