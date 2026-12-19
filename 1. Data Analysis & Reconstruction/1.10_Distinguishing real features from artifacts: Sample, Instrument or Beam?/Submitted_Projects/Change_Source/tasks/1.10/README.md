# 1.10 · Sample, instrument or beam?

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L173-L184) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P0 · medium effort · Replayed gain

Classify the cause of image changes in a TEM sequence using the frames and acquisition metadata.

[Baseline](../../tasks/1.10/baseline) · [Solutions](../../tasks/1.10/solutions) · [Results](../../tasks/1.10/results) · [Research](../../tasks/1.10/research) · [Lovro](../../tasks/1.10/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

**Local evidence** · 30 labelled series, 51.2 → 58.0 verified. Guard reached 65.9 in a preliminary comparison. Lovro’s thresholds score 90.7 (27/30) under leave-one-out, against 30/30 in sample.

Material constraints recovered three cases without losses. Guard gained one net hit over that rule but regressed on ice. On identical inputs, leave-one-out flips only the three instrument cases whose criterion has one or two dev examples (017, 045, 055); no sample or beam call flips. Guard’s nine errors, rebuilt uniquely from the review case IDs, are correct in both of Lovro’s variants. The apoferritin step exclusion and the ice dose limit were set on dev and are not covered, so 90.7 is an upper estimate. Not independently reviewed. On synthetic weakened-column sequences the stationary detector made zero errors in 432 sequences versus 18 for the step rule. The moving control made the same decisions as the step rule. Independent local replay (synthetic diagnostic). Nine false calls ruled out adaptive scaling. Independent synthetic check. Fixed scanning failed the earlier checks and timed out on replay. The remaining registration method missed 79 faults and raised six false alarms. Independent synthetic check. Overlap cut total errors from 96 to 11 of 432 against the fixed scan. Missed faults increased from four to eight. Keep the existing control. Independent synthetic check. The single-frame rule recovered one three-frame fault at the cost of 12 additional false calls. Both methods missed four of 24 single-frame faults. Independent synthetic check. Splitting rows reduced missed faults from five to three of 144. False calls increased from six to thirteen of 288. Keep overlap. Independent synthetic replay. Flanking correction prevented one single-frame miss against overlap but increased false calls from six to 17 of 288. All false calls came from sample stacks. Synthetic replay. Conditional screening missed six of 24 single faults, tying overlap. Total misses fell from eight to seven while false calls rose from four to six of 288. Synthetic replay. Temporal screening rescued three faults against overlap but increased false calls from seven to twelve in 432 stacks. Parity matched overlap on all 432 stacks, including six false calls and nine misses. No faults were rescued.

Last review [10](../../archive/swarm/karla-reports/reviews/10.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Average the three-class macro-F1 across all cases and the same metric on graphene and apoferritin. Average before rounding, on a 100-point scale.

## Data and access

The TEM-view challenge 05 kit contains 90 simulated series, about 9 MB. Only 30 are labelled, with 14 contested series from two specimen groups. The other 60 labels are withheld.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-10) · [Submission checklist](../../SUBMISSION.md)

Use the external kit with temview/scripts/c5_probe.py on the labelled subset. Compare the two confusion matrices to review 10. The exact Guard implementation is absent from the tracked reports. For the paired table and leave-one-out run solutions/lovro/classify.py, then compare_rules.py.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.10 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Test the apoferritin step exclusion and the ice dose limit on held-out series before relying on 90.7.
2. Trace sample-to-beam mistakes and lost instrument calls separately.
3. Remove each specimen group in turn and report sensitivity of both F1 components.

## Delivery requirements

Prepare one origin prediction per test series, explain the decision rules and flag uncertain cases without inferring test scores.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
