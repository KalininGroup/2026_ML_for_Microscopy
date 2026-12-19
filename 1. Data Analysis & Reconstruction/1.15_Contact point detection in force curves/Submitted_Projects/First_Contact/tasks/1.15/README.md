# 1.15 · Detect first contact on force curves

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L248-L260) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P1 · medium effort · Replayed gain

Estimate where the probe first touches the sample and flag ambiguous curves.

[Baseline](../../tasks/1.15/baseline) · [Solutions](../../tasks/1.15/solutions) · [Research](../../tasks/1.15/research) · [nanosurf notes](../../shared/nanosurf/BASELINE.md)

**Local evidence** · Verified timing agreement within two samples rose from 55.50% to 59.82% on one scan.

The linear change-point fit reduced the mean gap from 3.25 to 2.74 samples. With the same shuffle seed its advantage above chance grew only 0.14 percentage points. A constant detector could agree perfectly. A later fit dropped to 55.51%. Synthetic onset error improved in four additional strata. Both measured consistency checks failed. The paired gap grew in every block. Independent local replay (synthetic diagnostic). The onset rule responded to 97.08% of shifts, below the required 98%. Independent synthetic check. The shape fit reduced onset error from 0.7625 to 0.5225 samples against fixed onset. Paired agreement deteriorated. Independent synthetic check. The blend reduced labelled onset error to 0.490 samples versus 0.554 for shoulder and 0.724 for fixed. It passed replay, but both pairing checks against fixed failed on the first panel. Independent synthetic check. Onset error fell from 0.491 to 0.465 samples versus blend. The paired gap increased from 0.629 to 0.669 samples and agreement above shuffle fell from 884 to 858 of 1,200. Independent synthetic replay. Onset error improved against averaging but lost to blend by 0.015 samples. The paired gap grew from 0.66667 to 0.70000 samples. Synthetic replay. Paired rounding reduced labelled error from 0.83167 to 0.82750 samples. The paired gap still failed. Review 119 found one more sample of absolute error after rounding than with paired estimation. Eleven pairs improved and twelve worsened.

Last review [08](../../archive/swarm/karla-reports/reviews/08.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Measure the share of paired scans within two samples, their mean timing gap and agreement after shuffling. Contact accuracy requires independent labels.

## Data and access

One 14.8 MB SBS-PS example in nanosurf 2.0.7 has 10,000 paired positions. No independent contact labels or second material are available.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-15) · [Submission checklist](../../SUBMISSION.md)

From nanosurf run `python3 t115_contact.py` for the threshold and `python3 p13_t115_changepoint.py` for the earlier fit. Use review 08 for the corrected shuffle comparison with seed 42 reset per method.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.15 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Check timing error against independently marked contacts on another acquisition.
2. Test known shifts and a constant detector at the same coverage.
3. Measure error against retained coverage as ambiguous traces are excluded.

## Delivery requirements

Supply the detector, ambiguity flags and a cross-curve or cross-material comparison with label limitations.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
