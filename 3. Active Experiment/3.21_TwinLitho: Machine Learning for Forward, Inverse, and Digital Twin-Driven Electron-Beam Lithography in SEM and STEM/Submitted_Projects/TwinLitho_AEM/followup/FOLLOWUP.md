# Post-submission analysis, unpublished

**Question.** Does the Selected U-Net retain its advantage when physics gets the same per-layout dose, and does it outperform robust physics outside the training ranges?

The matched physics optimizer came within 0.02 mean IoU on both nominal decision sets. Under combined out-of-range conditions, robust physics slightly exceeded the network on average. These results concern simulated fidelity. They do not measure throughput or physical fabrication success.

## WP1 · Equal dose

We selected physics settings by nominal mean IoU across 36 validation masks only. Target exposure 2.0 and 200 steps won. Each step projects onto the dose interval [0, 4] with the same mean dose as the Selected U-Net for that mask. The largest mean-dose discrepancy across the comparisons was below 0.000001. The public plans came from the archived file. For fresh layouts we applied the submitted adjustment to checkpoint predictions.

| Layouts | Selected U-Net | Matched physics | Difference | Strict wins | Decision |
|---|---:|---:|---:|---:|---|
| Held-out | 0.8498 | 0.8365 | +0.0133 | 5/12 (41.7%) | Refuted |
| Fresh | 0.8709 | 0.8584 | +0.0126 | 24/48 (50.0%) | Refuted |
| Bowties | 0.9449 | 0.9412 | +0.0037 | 5/8 (62.5%) | Descriptive |

Support required a mean gain of at least 0.05 and wins on at least 75% of paired layouts. Physics within 0.02 or ahead refutes the proposed advantage. Other outcomes remain unresolved. The fresh two-sided Wilcoxon signed-rank test gave W = 536 and p = 0.7670 with one zero difference excluded. The effect threshold determines the decision. A large p-value alone cannot establish equivalence.

[Paired results](wp1/decisions.csv) · [Validation and split means](wp1/summary.csv) · [All layout scores](wp1/scores.csv) · [Dose plot](wp1/iou_vs_dose.png) · [Notebook](wp1_dose_control.ipynb)

## WP2 · Process shift

We reused each nominal plan. Robust physics minimized expected squared exposure error at the same dose using eight training-range draws (seed 2028) and the WP1 settings. The public shift falls within the training ranges and is excluded from the primary contrast. The primary mean equally weights eight single shifts and sixteen joint draws (seed 2027) on 48 fresh masks. The 12 held-out masks are separate.

| Layouts and conditions | Selected U-Net | Physics 35 | Matched physics | Robust physics | Network minus robust |
|---|---:|---:|---:|---:|---:|
| Fresh, all outside | 0.3106 | 0.1968 | 0.3325 | 0.3152 | −0.0045 |
| Fresh, single | 0.4727 | 0.3030 | 0.4958 | 0.4117 | +0.0610 |
| Fresh, joint | 0.2296 | 0.1437 | 0.2509 | 0.2669 | −0.0373 |
| Fresh, public reference | 0.4017 | 0.2211 | 0.4214 | 0.4624 | −0.0607 |
| Held-out, all outside | 0.2088 | 0.0997 | 0.2354 | 0.2146 | −0.0058 |

**Not supported.** The primary difference fell below +0.05. The submitted public-shift advantage over Physics 35 describes an in-range comparison. It does not extend to robust physics even on that reference shift. The single-shift result cannot replace the prespecified pooled test.

[Contrasts](wp2/decisions.csv) · [Per-condition means](wp2/summary.csv) · [All layout scores](wp2/scores.csv) · [Fixed conditions](wp2/conditions.csv) · [Shift plot](wp2/iou_by_condition.png) · [Notebook](wp2_out_of_range.ipynb)

## Scope and implementation choices

The [plan](TwinLitho_followup_plan.md) thresholds and shift conditions were unchanged. WP1 reused the three validation pilot layouts and saved the 35-step prefix of each 200-step run. The optional soft-Dice variant was omitted. The linear dose penalty is constant at fixed budget. WP1 took 327 seconds after approval for a possible overrun. The pinned CPU build could not use the Adreno GPU. See the [inventory](inventory.md), [WP1 notes](WP1_notes.md) and [WP2 notes](WP2_notes.md).

The same synthetic simulator generated and evaluated the patterns. Process draws and layouts are shared across comparisons. The fresh masks had appeared in earlier work and the public shift was known during development. No physical validation was performed. The official submission remains unchanged.
