# Planning probes

Small read-only scripts run in the planning session of 15 December 2026. They are the evidence
behind `docs/04-technical-plan.md`, `docs/07-model-and-methods.md` and items 11–20 of
`docs/02-dataset.md`. **They are not pipeline code**: the prototype HMM in P2 is deliberately
crude (plain EM, first-order event counts) and must not be imported by `src/bondkin`.

| Probe | Script | Measures | Run time |
|---|---|---|---|
| P1 | `p1_truth_kinetics_emission.py` | rates, c(t), gaps, step statistics and the ladder fit on `examples_bonds`, using the true k | ~20 s |
| P2 | `p2_proto_hmm.py <set>` | prototype HMM fitted by plain EM (`examples_bonds` or `examples_kinetics`) | ~2 min per set |
| P3 | `p3_fixed_point_at_truth.py` | one E-step at the true parameters of `examples_kinetics`; first-step D against D_anchor | ~1 min |
| P4 | `p4_ladder_and_scale.py` | ladder D_anchor/(k + delta), bond accuracy with truth-derived parameters, per-particle D scale | ~3 min |
| P5 | `p5_movie_summaries.py` | noise, gaps, landings, censoring for the 75 `data/` movies | ~40 s |

```bash
mkdir -p results/tables/probes
scripts/py scripts/probes/p1_truth_kinetics_emission.py > results/tables/probes/p1.txt
scripts/py scripts/probes/p2_proto_hmm.py examples_bonds > results/tables/probes/p2_examples_bonds.txt
```

All probes are deterministic (no random numbers). Their numbers are in-sample: the six example
movies. Units: µm, s, µm²/s, 1/s. P3 and P4 import the prototype from `p2_proto_hmm.py` in this
folder. Nothing here reads `test/`.
