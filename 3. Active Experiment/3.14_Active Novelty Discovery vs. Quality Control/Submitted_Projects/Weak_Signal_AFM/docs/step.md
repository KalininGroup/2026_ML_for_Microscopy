# Does the warning catch a sudden 30% current drop?

**Yes, in 80 of 80 simulated drops. The warning left affected readings in the map.** Both reference sites had to fall below 82% of their starting currents. The median warning came 10 calls after onset (range 1–19). None of these runs reached the stop threshold. The monitor raised no warnings in 80 matched healthy runs.

[Jiang et al., Figures 2 and 3](https://www.mdpi.com/1996-1944/12/3/459) observed a sharp transition to a less conductive state before full failure. We chose a persistent 30% step as a sensitivity test. The multiplier does not reproduce their measured I–V curves.

## What stays in the final map?

At 30% loss, the adaptive monitor kept an average of 22.2 affected readings per run, including 8.7 taken before the warning and 13.5 after it. Reference readings are excluded from training. The warning schedules closer monitoring and leaves prior labels and values intact. The final fit still uses the affected data that pass the local checks.

A stop requires both references below 50%. The sampler then relabels non-reference observations since the previous completed check as quarantined and refits without them. A warning counts as a completed check, so a later stop can leave earlier suspect data in the fit.

| Simulated step on cAFM recording | Local checks only | Fixed references | Adaptive references | Adaptive stops |
|---|---:|---:|---:|---:|
| Healthy | 0.769 | 0.795 | 0.780 | 0/80 |
| 30% loss | 0.818 | 0.831 | 0.835 | 0/80 |
| 90% loss | 2.090 | 0.953 | 0.966 | 80/80 |

Values are mean final RMSE divided by the clean map's spatial standard deviation. Lower is better. At 30% loss the adaptive error was **higher** than local checks alone by 0.0172 ± 0.0068 (paired standard error). Compared with fixed references the change was +0.0045 ± 0.0050. The 90% step triggered stops after a median of four calls with the adaptive monitor. No affected measurements remained in those fits. These comparisons include changes in sampling locations and coverage.

## Do false novelties disappear?

The recorded sample has real spatial variation, so we cannot call every candidate after the drop false. We also replayed a uniform current field using the same overview for sampling. Every spatial novelty there is false by construction. We count a retained initiating point once, excluding its confirming neighbours and separate single-pixel labels.

| Uniform current field | False events with local checks | Fixed | Adaptive | Adaptive scans with at least one false event |
|---|---:|---:|---:|---:|
| Healthy | 6 | 8 | 6 | 6/80 |
| 30% loss | 185 | 162 | 174 | 78/80 |
| 90% loss | 222 | 0 | 0 | 0/80 |

Of the 174 false events retained at 30% loss, 115 occurred between onset and warning and 59 came after the warning. This control tests whether labels survive. Its false-positive rate should not be extrapolated to a real specimen.

## Reproduce

Use the [transfer environment](transfer.md) from the repository root.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/step_benchmark.py
python scripts/report_step.py
```

The [1,440 runs](../results/step.csv) pair seeds 1100–1179 across three policies, three gains and two samples. Each run starts with ten shared locations and has a 50-call limit including probes. The recorded sample uses the original cAFM data on odd seeds and two planted regions on even seeds. The uniform sample uses one linear curve at every pixel. Gain changes in one call selected uniformly from 11–36. Each reading includes lognormal jitter with log standard deviation 0.05, matched by call number. There are no injected transient artifacts.

Counts start at the selected onset, including the corresponding window on healthy controls. The first signal is a warning or stop. Before and after counts partition retained observations only on runs with a signal. Relative RMSE is undefined for the uniform field, so the CSV supplies absolute RMSE in log-current units there.
