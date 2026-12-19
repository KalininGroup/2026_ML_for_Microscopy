# What if Claude and the rules saw the same measurements?

**Follow-up.** The [168-scan replication on five recordings](../validation/README.md) found a smaller benefit than the five out of five in our small holdout. Use the larger study for estimates.

In our [original experiment](../../docs/agent.md), Claude and the fixed controller visited different points. A later comparison of their first ten readings matched the starting curves, but the two methods could still ask for different follow-ups.

Here the controller collected each scan once. Claude Sonnet 5.5 reviewed that complete sequence, including the same repeats and neighbors. We kept the injection labels and the rules’ decisions hidden. Both filters used the same 128 samples per curve at the same numerical precision. The controller had the sample overview and acted as it went. Claude could see later evidence but could not choose a measurement. This separates filtering from navigation, while leaving a difference in when each reader could decide.

## First 12 scans

Of 600 measurements, 30 were instrument checks excluded from both maps. Of the remaining 570, 66 had a simulated artifact and 504 had no injection.

| Outcome | Fixed rules | Claude | Difference, Claude minus rules |
|---|---:|---:|---:|
| Artifacts excluded | 18/66 (27.3%) | 52/66 (78.8%) | +51.5 percentage points |
| Unmodified readings excluded | 0/504 | 31/504 (6.2%) | +6.2 percentage points |
| Mean normalized map error, lower is better | 0.894 | 0.901 | +0.007 |

Claude caught more artifacts on all 12 scans. Both filters rejected 17 of the same artifacts. Claude alone rejected 35 more, the rules alone rejected one, and both missed 13. Most of those misses were leakage currents.

| Injected fault | Fixed rules | Claude |
|---|---:|---:|
| Contact lost midway | 7/13 | 13/13 |
| Gain step | 2/16 | 15/16 |
| Telegraph noise | 3/14 | 14/14 |
| Hum | 5/8 | 8/8 |
| Leakage | 1/15 | 2/15 |

We resampled twelve whole paired scans 20,000 times. The 95% percentile intervals for the differences were +39.7 to +63.5 percentage points for artifact detection, +2.0 to +10.7 points for clean readings lost, and −0.056 to +0.063 for map error. The two-sided scan-level sign-flip test for detection gives 2/4,096 (p ≈ 0.00049). These estimates describe one simulator setup. Reusing a recording limits what they say about different samples or real instruments.

**An idea from these results.** All 31 clean readings Claude flagged had been labeled normal by the controller. Among the 40 readings the rules labeled as possible discoveries, Claude flagged six of the eight injections and none of the other 32. Including neighbors can count several readings from one event. Among just the readings that initiated a discovery call, Claude flagged three of four injections and none of the 11 unmodified readings. These observations suggested a selective second opinion. We tested it separately.

[First plan](protocol.md) · [Locked inputs](inputs.json) · [Scan results](scans.csv) · [All 600 readings](readings.csv)

## A second opinion on 12 fresh scans

Before collecting this second set of replies we fixed the following review policy. The controller still picks every site and rejects readings as usual. Claude reads the full scan without knowing the controller’s labels. If the controller marks a reading as a potential discovery and Claude flags it, set it aside for review. Leave all other controller decisions alone.

**Of 49 candidate readings, Claude flagged all five that contained an injected artifact and one of the other 44.** The five came from only three scans, involving telegraph noise and loss of contact. When counting only the sites that initiated a discovery call, Claude flagged 3/3 injected and 0/15 unmodified readings. The other flagged readings were confirming neighbors. A reading without an injected fault is not proof of a discovery.

![All six candidate readings flagged by Claude, with the injected fault or unmodified status](holdout/flagged.svg)

[High-resolution figure of the six flagged readings](holdout/flagged.png)

### What happens if we withhold flagged readings?

The 12 scans provided 600 measurements including 32 reference checks. These results use all 568 eligible readings. A candidate flag is a reason to check a measurement. We simulated withholding it to quantify the cost.

| Filter | Artifacts excluded | Unmodified readings excluded | Mean map error |
|---|---:|---:|---:|
| Fixed rules | 22/54 | 0/514 | 0.879 |
| Claude alone | 45/54 | 46/514 | 0.881 |
| Fixed rules plus selective review | 27/54 | 1/514 | 0.866 |

The additional review caught five artifacts beyond the rules and flagged one extra clean reading. That mistake mattered. Reading 24 of scan 74011 was inside the planted conducting region. Of 62 unmodified observations across the three scored regions, the rules kept 62 and the other two filters kept 61. **Use the disagreement to request a check before discarding a possible discovery.** No extra measurements were taken to settle the disagreement in this test.

Map error decreased on three scans, increased on one, and stayed unchanged on eight. Scan 74004 accounts for about 88% of the net improvement. The 0.013 mean reduction is too fragile to claim a consistent improvement. Leakage remained hard for both readers. Claude caught 2/10 leakage artifacts and the rules caught 1/10.

[Holdout plan](holdout/protocol.md) · [Locked inputs](holdout/inputs.json) · [Scan results](holdout/scans.csv) · [All 600 readings](holdout/readings.csv)

## Scope and verification

The simulator draws from one previously used cAFM recording with the same two planted regions, healthy tip and 5% log gain jitter. Each measurement has a 10% chance of an injection from five equally likely kinds. This test deliberately separates isolated faults from persistent tip loss. The original nine-kind autonomous study and its video use different conditions and should be reported separately.

Each run starts at ten random sites. The controller takes up to 40 more measurements, including references. It sees the same curves that Claude receives, rounded to 128 integer samples relative to each peak before either reader uses them. Both maps use the same Gaussian process, refitted from scratch on each retained subset. Error is RMSE divided by the spatial standard deviation of the true map, so a constant prediction of the true mean scores 1.

Each of the 24 model responses came from one isolated Claude Code session (Sonnet 5.5, medium effort, tools disabled). We stored the first valid response for every scan. No decisions were regenerated or removed. Each round’s local input manifest commits to the prompt, measurements and scoring data with SHA-256 hashes. This is a local audit trail, not external preregistration. Replaying stored replies is deterministic in the tested environment. Fresh model replies may vary.

### Reproduce without a model account

Use Python 3.12, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0 and mexpsimu 0.1.1. Run from the project root.

```sh
python experiments/score_review.py
python experiments/review_figure.py
python -m pytest -q tests/test_paired_review.py
```

The first two commands verify frozen inputs and regenerate the CSVs and figure. The tests can also verify the tables in place. Neither step contacts Claude. The [collection script](../paired_review.py) contains the prompts and collection settings. Only its explicit `--collect` mode can make model calls. The fixed controller and live demo remain unchanged.

Prepared by Amine Ait Elamiri with Codex. Claude Sonnet 5.5 supplied the blinded judgments.
