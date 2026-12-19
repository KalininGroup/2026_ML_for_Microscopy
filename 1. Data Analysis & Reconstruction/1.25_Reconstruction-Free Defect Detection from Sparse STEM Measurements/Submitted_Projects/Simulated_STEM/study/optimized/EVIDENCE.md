# What processing and review cost

## Balanced timing on 48 simulated fields

The question is whether direct scoring remains faster when both physical readers have an optimized implementation. On this one Mac the answer was yes. The optimized completion path was also below the illustrative 100 ms target on all 384 calls. The detector was never connected to an instrument.

| Implementation | Median of field medians | Raw p95 | Worst | Calls below 100 ms | Native fallbacks |
|---|---:|---:|---:|---:|---:|
| A · Direct, reference | 55.38 ms | 60.71 ms | 121.38 ms | 383/384 | — |
| B · Completed, reference | 154.43 ms | 160.94 ms | 180.78 ms | 0/384 | — |
| C · Direct, optimized | 38.83 ms | 44.42 ms | 63.54 ms | 384/384 | 8 |
| D · Completed, optimized | 59.51 ms | 65.53 ms | 70.16 ms | 384/384 | 0 |

The D minus C difference was **20.68 ms** with paired descriptive 95% range **20.42–20.96**. The ratio was 1.532 [1.524, 1.543]. C was faster for all 48 field medians. Optimizing both paths preserved only 20.9% of the original 99.06 ms gap. All 768 optimized comparisons matched their reference outputs exactly on this setup, including charged fallbacks. No labels were scored on this timing panel.

Twelve simulated parents each contained 0, 1, 30 or 149 vacancies. Each parent supplied two correlated views and four repetitions per path. The four balanced orders were ABDC, BCAD, CDBA and DACB. Every call paid for mask construction, measurement gathering, validation, fresh registration, scoring and list creation. The warm clock excluded compilation, process startup, disk I/O, verification, instrument readout and motion. A fresh command also incurs interpreter overhead. The reported intervals used 10,000 paired resamples of whole parents within burden strata. They do not characterize a different machine or camera.

[Timing distributions](evidence/times.csv) · [Contrasts](evidence/contrasts.csv) · [List counts](evidence/counts.csv) · [Parity](evidence/parity-summary.csv) · [Recorded decision](evidence/timing-decision.json)

## Would screening the extra candidates erase the gain?

This post hoc calculation uses **only those same timing calls**. Sum arithmetic means times 384 to compare total software time. C saved 7,842.53 ms across the balanced repetitions and proposed 16,744 inspections. D proposed 16,452. The extra 292 entries matter whenever review runs in series.

With equal additional time t in milliseconds for each entry, the time saved by direct scoring is 7,842.529374 − 292t ms. It becomes negative above **26.86 ms per entry**. At an assumed 30 ms direct would take 917.47 ms longer in total. These repetitions represent a hypothetical workload. No human review was timed. Parallel review, different costs of misses, or fixed inspection limits change the decision.

## Accuracy and inspection capacity on separate fields

Every comparison below uses equal measured pixels within each pair. Counts combine native and additional read-noise views of the same simulated parents. Positive differences mean more for Direct. Continuous selects variable-length lists. The fixed limits force a list on every field, including intact ones, and measure ranking only.

| Panel | Extra Continuous inspections | Extra true hits | Extra false calls | Hit difference at 40 per view | Hit difference at 150 per view |
|---|---:|---:|---:|---:|---:|
| 564 thin-scatterer simulations | +1,087 | +737 | +350 | −6 | −34 |
| 21 previously studied EMSeek simulations | +611 | +593 | +18 | 0 | −37 |
| 128 changed-law B simulations | +59 | +22 | +37 | −4 | −1 |

On the 564 fields, pooled F1 was .97135 versus .96694. On EMSeek, direct recovered 1,790/6,266 target appearances and completion 1,197/6,266, or 28.6% and 19.1%. The 128-field B panel used separate calibration from an additive image model. Its **Physical** and **Completed** rows are shown here. No lattice CNN results are substituted. These cohorts are distinct from the clock study. Direct yielded no extra correct calls at either fixed review budget on these panels.

Use `python3 -IBS evidence.py --panel emseek --view noisy` or inspect [all 54 rows](evidence/inspection.csv). Choose study, emseek or shifted and native, noisy or pooled. Review-time sensitivity always refers solely to the 48-field clock sample. [Source details](NOTICE.md) record the provenance of the rows.
