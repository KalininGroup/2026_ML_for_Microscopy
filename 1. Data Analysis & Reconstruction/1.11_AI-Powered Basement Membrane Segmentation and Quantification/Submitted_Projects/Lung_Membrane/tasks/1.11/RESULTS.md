# 1.11 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Frane’s ensemble averaged 0.6782 Dice on nine TEM masks. External SBF-SEM check fell to 0.0422.

The best single TEM model scored 0.6738. The six-model ensemble reached 0.8231 centerline Dice. The separate four-model test on another microscope failed, making those morphology estimates unreliable.

No independent review in this snapshot.

## Sources for this handover

[Baseline](../../tasks/1.11/baseline) · [Solutions](../../tasks/1.11/solutions) · [Data](../../tasks/1.11/data) · [Frane](../../tasks/1.11/solutions/frane) · [bio-seg notes](../../shared/bio-seg/BASELINE.md) · [data-access-b notes](../../shared/data-access-b/BASELINE.md)

- [tasks/1.11/solutions/frane/HANDOFF.md](../../tasks/1.11/solutions/frane/HANDOFF.md)
- [tasks/1.11/solutions/frane/out/ens_all.json](../../tasks/1.11/solutions/frane/out/ens_all.json)
- [tasks/1.11/solutions/frane/out/k_effb4.json](../../tasks/1.11/solutions/frane/out/k_effb4.json)
- [tasks/1.11/solutions/frane/out/final_measurements.json](../../tasks/1.11/solutions/frane/out/final_measurements.json)
- [archive/swarm/results.jsonl](../../archive/swarm/results.jsonl)

## Original result rows

[baseline-b_dark · 104](../../archive/swarm/results.jsonl#L104) · [baseline-b_ridge_bright · 105](../../archive/swarm/results.jsonl#L105) · [baseline-b_rf · 106](../../archive/swarm/results.jsonl#L106) · [m-F1-01 · 107](../../archive/swarm/results.jsonl#L107) · [m-F1-01 · 108](../../archive/swarm/results.jsonl#L108) · [m-F1-01 · 109](../../archive/swarm/results.jsonl#L109) · [k_dino_b_self · 110](../../archive/swarm/results.jsonl#L110) · [k_dino_b_self_teacher · 111](../../archive/swarm/results.jsonl#L111) · [k_dino_s_self · 112](../../archive/swarm/results.jsonl#L112) · [k_dino_s_self_teacher · 113](../../archive/swarm/results.jsonl#L113) · [k_effb4 · 114](../../archive/swarm/results.jsonl#L114) · [k_unet34_long_cl · 115](../../archive/swarm/results.jsonl#L115) · [k_unet34_self · 116](../../archive/swarm/results.jsonl#L116) · [k_unet34_self_teacher · 117](../../archive/swarm/results.jsonl#L117) · [ens_all · 118](../../archive/swarm/results.jsonl#L118) · [final4_sbf_external · 119](../../archive/swarm/results.jsonl#L119)

## Candidate methods, including untested ideas

[m-S6-05 · 45](../../archive/swarm/methods.jsonl#L45) · [m-S6-06 · 46](../../archive/swarm/methods.jsonl#L46) · [m-S2-02 · 75](../../archive/swarm/methods.jsonl#L75) · [m-S2-06 · 79](../../archive/swarm/methods.jsonl#L79) · [m-S2-08 · 81](../../archive/swarm/methods.jsonl#L81) · [m-S2-09 · 82](../../archive/swarm/methods.jsonl#L82) · [m-S2-11 · 84](../../archive/swarm/methods.jsonl#L84) · [m-S2-12 · 85](../../archive/swarm/methods.jsonl#L85) · [m-P9L-20 · 126](../../archive/swarm/methods.jsonl#L126) · [m-P9L-21 · 127](../../archive/swarm/methods.jsonl#L127) · [m-P9L-22 · 128](../../archive/swarm/methods.jsonl#L128) · [m-P9L-23 · 129](../../archive/swarm/methods.jsonl#L129) · [m-P9L-24 · 130](../../archive/swarm/methods.jsonl#L130) · [m-P9L-25 · 131](../../archive/swarm/methods.jsonl#L131) · [m-P9L-28 · 134](../../archive/swarm/methods.jsonl#L134) · [m-F1-01 · 180](../../archive/swarm/methods.jsonl#L180) · [m-F1-02 · 181](../../archive/swarm/methods.jsonl#L181)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
