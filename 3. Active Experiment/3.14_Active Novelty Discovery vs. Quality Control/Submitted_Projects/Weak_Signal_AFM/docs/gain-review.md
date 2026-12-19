# Should we correct a weak signal automatically?

A current measurement depends on the sample and on the instrument. Multiplying the instrument sensitivity by 0.7 or multiplying the whole sample’s current by 0.7 gives the same observed curve. This remains true at a reference site on that same sample. An independent stable standard could separate these explanations.

**Our default remains a warning at mild loss.** We tested an optional alternate map offline. In 100 simulated 30% step losses, adjustment improved map error on 52 scans. If the sample itself changed uniformly instead, the identical adjustment made 98 of the 100 maps worse. This is a paired rescore of the same observations under two different assumptions about truth.

## What did the alternate fit use?

1. Run the adaptive controller unchanged. Keep the original output. Each scan uses spread sampling with at most 50 measurements, including visits.
2. If the controller warned but never stopped, compare the currents at the two revisited sites to their own initial values. Average the two log ratios and clip the estimated gain to 0.5–1. A single passing reference resets the estimate to 1.
3. Assume unit gain at the last completed check before the warning, or after the ten starting measurements if there was no earlier check. Interpolate in log space between checks, holding the final estimate through the last call.
4. Subtract that log gain from the retained readings and refit the same Gaussian process at the same sites. This step changes no acquisition, decision, rejection or stop. Neither true onset nor gain is an input to correction.
5. Score both maps against the initial clean map. For the abrupt 30% case, also score the **same maps** against a final clean sample at 70% of its original current. No second set of scans is claimed.

The counterexample assumes an unchanged overview, a uniform multiplicative shift and the same noise. It illustrates a limit of what these data can identify. It does not measure how often such sample changes occur.

## Results

Each row uses 100 paired runs, seeds 41000–41099. Even seeds add two planted regions. Negative change favors adjustment. Unchanged runs are included in the mean. The uncertainty is one standard error of the paired differences across seeds. Map error is RMSE divided by the target’s spatial standard deviation.

| Condition | Adjusted | Improved | Original | Alternate | Change ± SE |
|---|---:|---:|---:|---:|---:|
| Healthy | 0 | 0 | 0.7712 | 0.7712 | 0 |
| Healthy with noise and artifacts | 4 | 1 | 0.8038 | 0.8082 | +0.0043 ± 0.0026 |
| Sudden 30% tip loss | 100 | 52 | 0.8054 | 0.7951 | −0.0103 ± 0.0067 |
| Gradual 30% tip loss | 99 | 45 | 0.7932 | 0.7907 | −0.0025 ± 0.0048 |
| Variable ramp with artifacts | 42 | 22 | 0.8945 | 0.8799 | −0.0146 ± 0.0056 |
| Sudden 90% tip loss | 0 | 0 | 0.9565 | 0.9565 | 0 |
| Same 30% observations, changed sample target | 100 | 2 | 0.8936 | 1.0086 | +0.1150 ± 0.0075 |

The variable ramp showed the clearest average gain within this simulation. The first two 30% changes are small relative to their uncertainty. The 90% case uses the existing stop policy, so there is no alternate fit. All six conditions use one cAFM recording. The [earlier step study](step.md) uses 80 different starts and compares different acquisition schedules. Here the two fits share every reading.

## Reproduce

From the repository root with [these versions](../scripts/requirements-summary.txt), run the report on the saved results or regenerate them first.

```sh
python scripts/reconstruct.py --report
python scripts/reconstruct.py --workers 4
```

[Estimator](../src/gain_review.py) · [Paired results](../results/gain-review.csv) · [Scenario definitions](../scripts/drift_benchmark.py) · [Matched cases](../experiments/README.md)
