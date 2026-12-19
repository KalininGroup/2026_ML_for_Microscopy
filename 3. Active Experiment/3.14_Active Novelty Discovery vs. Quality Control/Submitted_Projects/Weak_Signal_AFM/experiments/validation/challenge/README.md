# Can the reviewer recognize a smooth leak?

**The apparent advantage did not repeat.** In the [main comparison](../README.md), all the extra injected faults Claude caught over a simple downward-step ranking were leaks from two scans. We froze a new [test plan](protocol.md) and [screening record](inputs.json) before any of these follow-up reviews. We separated the test into two questions.

## What if we know a scan contains a leak among the possible discoveries?

We screened 256 new simulations per recording. With the usual 10% mixture of five faults, 33 scans on the original grid and 12 on the Ræder grid had a leak among the readings labeled as discoveries. We took the first 12 qualifying seeds on each. The selection uses simulator truth. Claude saw the usual full sequence once, with no labels, hints about selection or indication of the test arm. We scored the candidates only. These figures apply to deliberately selected scans and stay separate from the main results.

| Recording | Scans with a leak flagged, 95% Wilson interval | Individual leak readings flagged | Other faults flagged | Unmodified candidates flagged | Total flags |
|---|---:|---:|---:|---:|---:|
| Original cAFM | 0/12 (0–24%) | 0/13 | 1 | 1 | 2 |
| Ræder cAFM | 1/12 (1.5–35%) | 1/21 | 0 | 0 | 1 |

We also tried two rankings at exactly the same number of flags per scan. One favors the largest downward step. The other favors the largest median signed step, since simulated leakage adds a steady positive ramp. Both found zero leaks on the first recording and one on the second. The same single scan was a hit for all three methods. In scan 88070 the ramp rule chose a different leak from the other two methods.

**Most of the time there was no flag to allocate.** In 10 of the 12 original scans and 11 of the 12 external scans Claude flagged no discovery candidate at all. Both numerical rankings then received zero slots. These comparisons only test the order in which candidates would have been reviewed at this budget. They cannot settle whether either rule could do better by choosing its own review count.

## How often would review interrupt an unmodified scan?

We also kept **every** one of 24 new scans per recording with zero added faults, healthy tip and the usual gain jitter. Unmodified readings can still have native anomalies in the recorded curves. Rechecking every flag once would incur the costs below. These are hypothetical additional calls beyond the 50-call scans. We did not simulate or assume that a repeat would settle a disagreement.

| Recording | Scans sent for review | Scans flagged, 95% Wilson interval | Flags / candidate readings | Potential extra calls |
|---|---:|---:|---:|---:|
| Original cAFM | 18/24 | 4/24 (6.7–35.9%) | 5/81 | 5 per 1,200 (0.42%) |
| Ræder cAFM | 8/24 | 4/24 (6.7–35.9%) | 6/38 | 6 per 1,200 (0.50%) |

The average measurement cost looks small. A flag still interrupts about one in six control scans on each recording. Keeping raw measurements and asking for confirmation is safer than an automatic purge when the unusual feature may be real.

## Audit

The 512 screened scans and 48 controls use seeds separate from all earlier trials. Of these, 24 selected leakage scans and all 48 controls were scored. Fifty of those 72 needed a model review. All responses were saved before scoring. The other 22 had no candidates. Multiple readings can come from one discovery. The intervals count independent simulated trajectories conditional on each recorded grid.

[Summary](summary.csv) · [Scans](scans.csv) · [All candidates](candidates.csv) · [Blinded replies](replies/) · [Selection](../../validation_challenge.py) · [Scoring](../../challenge_report.py) · [Reproduction instructions](../README.md#inspect-and-reproduce)
