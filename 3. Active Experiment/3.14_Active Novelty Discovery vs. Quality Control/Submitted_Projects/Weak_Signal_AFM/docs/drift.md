# Earlier warnings with fewer healthy-site revisits

**For a 50-call scan, use the adaptive monitor when mild sensitivity loss matters.** Its warning lets the scan continue. Prefer the original schedule if the main risk is a sudden severe failure and map accuracy after stopping is the priority.

![One replay showing probe times, first warnings and stops](../results/drift-timeline.png)

Section 8 of the [challenge notebook](../notebooks/novelty_3_14.ipynb) generates this illustration from seed 0. The benchmark below uses separate seeds.

The [sudden 30% loss test](step.md) measures warning delay, false novelty labels and map error after a step.

## Operating rule

1. The first ten points establish two references from the highest retained log currents. We assume the sample stays stable and the initial tip is healthy.
2. On each retained point chosen by the search policy, accumulate downward prediction errors. Divide the difference between predicted and measured log current by the predicted standard deviation, with a 0.05 floor. Clip to ±2, subtract 0.4, add to the running total and floor it at zero. A score of 3.5 or a single shortfall of 0.70 log units requests an early check after at least three calls. We exclude neighbors, follow-ups and repeats from this score.
3. Otherwise, check after 18 calls, or after six if the last check suggested more than 10% loss. Check near the end when two to four calls remain and at least six have elapsed. The sampler finishes its current decision before polling, so gaps can be longer. Every probe costs one call.
4. Revisit the first reference. Below 82% of starting current, test the second. If both fall below 82%, record the first warning and continue. If both fall below 50%, stop and exclude the batch since the previous completed check from the final fit. References never train the map. A moderate warning alone does not remove or correct data.

## Paired replay

Each row represents 80 simulated starts per policy on one recorded cAFM dataset. The fixed baseline checks every eight calls and signals only when both sites fall below 50%. A hit is the first signal at or after onset. For the adaptive monitor it can be a warning or immediate stop. The “early” column counts warnings strictly before the gain reached the simulated plateau. Latency is the median call index difference among hits only. Maps use the same relative RMSE as the [initial benchmark](transfer.md), lower is better.

| Scenario | Hits fixed → adaptive | Adaptive early | Adaptive stops | Median lag fixed → adaptive | Map error fixed → adaptive |
|---|---:|---:|---:|---:|---:|
| 30% loss over 20 calls | 0 → 79 | 44 | 0 | — → 18 | 0.797 → 0.794 |
| 60% loss over 20 calls | 80 → 80 | 73 | 79 | 21.5 → 13 | 0.927 → 0.928 |
| Variable ramp with artifacts | 38 → 80 | 70 | 38 | 20.5 → 13.5 | 0.878 → 0.883 |
| Late ramp with artifacts | 5 → 43 | 40 | 3 | 13 → 11 | 0.814 → 0.807 |
| Sudden 90% loss | 80 → 80 | — | 80 | 5 → 4 | 0.948 → 0.984 |

The variable and late hit groups differ between policies, so their median delays are descriptive. For late ramps, 66 of 80 would reach at least 18% loss within the budget. The adaptive monitor detected 43 of those 66. A fault can start after the last probe. On sudden losses the longer unchecked batch can discard good points. The mean paired increase in relative error was 0.036 ± 0.010 standard error across seeds.

## Cost with stable sensitivity

| Condition | References per scan, fixed → adaptive | References + repeats + neighbors | Distinct sites | Adaptive false warnings |
|---|---:|---:|---:|---:|
| Healthy | 3.96 → 2.16 | 7.88 → 6.24 | 45.98 → 47.77 | 0/80 |
| Transient artifacts | 3.99 → 2.21 | 9.34 → 7.80 | 45.36 → 47.11 | 0/80 |
| Transients with higher jitter | 3.99 → 2.46 | 9.36 → 8.01 | 45.34 → 46.85 | 0/80 |

Healthy reference calls fell from 317 to 173 (45.4% fewer). Counting repeats and neighbor checks too, 630 fell to 499 (20.8% fewer). Both policies spent all 50 calls on healthy runs. The adaptive schedule redistributed the savings to new sites. Healthy relative error changed from 0.788 to 0.780. When a 30% loss was actually present, the monitor spent **more** on references, averaging 5.53 instead of 3.96.

## What changed detection?

We isolated the threshold from the timing. With the same two thresholds and a fixed eight-call schedule, 80/80 mild losses triggered a warning and none stopped the scan. That policy used 3.99 references per healthy scan and raised 3/80 false warnings under higher jitter. With only a stricter stop threshold at 82%, all 80 mild-loss runs stopped, raising average map error to 0.910. Separating a warning from a stop preserves coverage. Adaptive timing mainly saves calls.

## Reproduce

Run in the [transfer environment](transfer.md) from the repository root.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/drift_benchmark.py
python scripts/report_drift.py
```

[Raw results](../results/drift.csv) cover 2,560 replays. Development used seeds 200–219. Evaluation used 1000–1079 for each condition, with the two planted regions on even seeds and the original recording on odd seeds. The fixed two-threshold control was added after the first comparison, using the same seeds. All runs use spread sampling and the same starting points within a seed. Gain jitter and transient events are matched by call index. The monitor receives only online measurements, predictions and the remaining budget.

Linear ramps start on a uniformly drawn call from 11–23, or 32–45 in the late group. At onset the first increment applies. Randomized ramps last 10–30 calls, with terminal loss drawn uniformly from 25–85% and log jitter from 0.03–0.09. The abrupt control starts at call 11–36. Standard log jitter is 0.05, higher jitter is 0.09, and transient injection probability is 5% where present.

These are synthetic gain changes, not confirmed tip wear. Zero false warnings here cannot rule out false alarms on real scans. Global sample changes, unstable reference sites, correlated noise, additional tip travel and recovery after a stop remain untested.
