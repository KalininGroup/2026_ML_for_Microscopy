# Which readings should a stop remove?

A warning does two things in the original controller. It requests more frequent checks, and it sets the start of the next batch. That second choice matters if the tip keeps getting worse.

In [the noisy 65% loss case](../experiments/stress.csv) with seed 42040, loss started at reading 11. The first reference pair triggered a warning at 30. The next pair stopped the scan at 35. Discarding only the latest batch left 18 weak readings in the fit, including a false discovery label at 11.

[LastPassGuard](../src/quarantine.py) rolls back past consecutive warnings to the last check that passed, or to the initial ten points if none passed. It fixes that example without spending a measurement. A later pass ends a warning sequence. Only a confirmed stop can change which readings we use. Pass this guard to the existing loop with `guard=LastPassGuard()` to opt in.

## Why the original policy remains the default

| Condition | Stops | Fits changed | Weak readings kept, original → stricter | Extra clean readings lost | Mean map error, original → stricter |
|---|---:|---:|---:|---:|---:|
| Healthy with artifacts | 0 | 0 | 0 → 0 | 0 | 0.8363 → 0.8363 |
| Sudden 65% loss | 200 | 4 | 14 → 0 | 32 | 0.9761 → 0.9763 |
| Sudden 65% loss with artifacts | 199 | 3 | 30 → 17 | 19 | 0.9839 → 0.9844 |
| Gradual 65% loss with artifacts | 199 | 61 | 358 → 75 | 465 | 0.9656 → 0.9803 |

Each row contains 200 pairs. Counts are totals over all scans. Weak means taken at or after degradation begins, including partial losses and any coincident artifacts. Clean means before degradation with no injected artifact. References never enter the fit. A scan that never stops gets no correction. Error is RMSE divided by the spatial standard deviation.

Stricter rollback can help when retaining even one weak reading is expensive. It also removes valid data and reduces coverage. Map error rose most in the gradual test. We kept this as an explicit option and left all original comparisons on the standard policy.

## Reproduce

Use the [summary dependencies](../scripts/requirements-summary.txt) and run `python scripts/check_rollback.py`. The [800 pairs](../results/rollback.csv) use 200 fresh random starts (43000–43199), a 50-call budget and log jitter 0.12. Even seeds add two regions. Where present, transient artifacts affect 5% of calls in expectation. Loss begins at a random call from 11 through 36 and takes one or ten readings to reach its final value.

The script runs both policies and verifies the same sites, currents, faults, roles, warnings, reference checks and stops. Only scoring uses the true onset and artifact labels. Seed 42040 motivated the change and is excluded from this comparison. A [regression test](../tests/test_quarantine.py) keeps that example separate.
