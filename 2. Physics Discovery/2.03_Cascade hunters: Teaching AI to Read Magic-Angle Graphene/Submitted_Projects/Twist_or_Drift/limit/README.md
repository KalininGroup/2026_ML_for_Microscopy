# Testing a more conservative alarm rule

A false alarm means calling an angle change when the simulated angle stayed fixed. Detection is measured on its paired alternative with a 0.02° angular step. Screening and tunnelling ratio may stay fixed, change separately, or both change. The question is whether every field and background can meet both requirements.

- **Calibration.** Use the [prior scores](../results/binary/design.json), seed 912800. Each initial family of screening and ratio values has equal weight. Six replicate measurements of each source were available. The [first noise study](../results/noise/summary.json), seed 912820, revealed a failure. It is development evidence for this follow-up.
- **Timing.** The [plan](../risk/LIMIT.md) and [acquisition code](../risk/limit_test.py) were recorded at 01:00:40 UTC on 18 December. Acquisition and policy design overlapped. The policy designer received calibration data and the earlier summary, with no access to the new outcomes. [One primary rule](policy.json) was fixed at 01:03:43 UTC and its [hashes recorded](received.utc) before we inspected the new scores. These are local records, not third-party timestamps.
- **Test.** Seed 912830 gives 24 fresh acquisitions of each of 44 origins in 12 familiar families. Each has three physical fields, four drift levels, two rendering grids, eight interventions and two noise levels. There are 405,504 pairs. Acquisitions share simulated materials, conditions and random draws across comparisons. They are not 405,504 independent materials.
- **Decisions.** Keep the same networks and score. Use a weighted 97.5th percentile of negative scores instead of the earlier 96th percentile. Thresholds are 2.179434 when the survey assigns at least half the probability to HF2, and 2.596194 otherwise. Compare with zero, the previous cutoffs and one fixed threshold of 2.30. The single threshold was selected on calibration data as a secondary control. Never choose a threshold using a test cell.
- **Outcome.** The primary test needs a false-alarm rate strictly below 5% and sensitivity of at least 50% in all 24 native cells. The uniform grid supplies a separate check. Extremes across cells need not come from the same cell.

| Cutoff | Native passes | Maximum false alarms | Minimum detection | Uniform passes | Maximum false alarms | Minimum detection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero | 12 / 24 | 10.55% | 70.75% | 14 / 24 | 10.89% | 69.81% |
| Previous | 22 / 24 | 5.58% | 63.52% | 22 / 24 | 5.77% | 62.20% |
| Single 2.30 | 24 / 24 | 4.08% | 58.09% | 24 / 24 | 2.93% | 56.23% |
| Primary | 24 / 24 | 3.52% | 58.72% | 24 / 24 | 3.23% | 57.01% |

The more conservative rule gives up some detections. The simple control also passes and has a lower maximum on the uniform grid. Neither threshold is always best. With 20,000 paired family resamples, the 95% interval for the maximum native false-alarm rate spans 2.02% to 7.01%. For the minimum native detection rate it spans 53.60% to 62.83%. The corresponding uniform intervals span 2.08% to 5.38% and 46.20% to 62.67%. These intervals condition on the trained banks and fixed thresholds. They do not cover the full development process. The observed performance is confined to these simulations.

See [all cells and family rates](../results/limit/summary.json), [calibration diagnostics](receipts.json) and the [cost of moving the thresholds](addendum.json). The separate [sweep-direction experiment](../results/mixpath/summary.json) remains difficult. Neither challenge prediction table changed.

## Recount without training

From the repository root with NumPy installed, run the following.

```bash
python limit/policy.py results/binary limit --dev results/noise/summary.json --verify
python risk/limit_stats.py results/limit limit results/noise/locked.json --verify
python replicate/audit_limit.py
```

The last program bypasses the scoring modules and reconstructs every rate from the two stored arrays using integer frequency weights. It infers the intervention from material coordinates. The [reproduction guide](../REPRODUCE.md) also explains how to simulate the acquisitions again.
