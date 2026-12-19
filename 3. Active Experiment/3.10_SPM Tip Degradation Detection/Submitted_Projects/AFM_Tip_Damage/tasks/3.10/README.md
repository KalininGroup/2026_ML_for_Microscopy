# 3.10 · Detect probe wear during scanning

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L743-L761) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P1 · high effort · Negative

Detect tip degradation from incoming scan lines while limiting false alarms.

[Baseline](../../tasks/3.10/baseline) · [Solutions](../../tasks/3.10/solutions) · [Research](../../tasks/3.10/research) · [active-b notes](../../shared/active-b/BASELINE.md)

**Local evidence** · On 14 events, zero clean alarms cost six more misses. Mean delay rose from 309 to 408 lines.

The original detector triggered on one of six clean scans. The best zero-alarm variants detected just one event. Thirty clean calibration scans cannot establish a 5% risk bound at 95% confidence. Grating median delay fell from 78 lines to one. The two false alarms among nine clean fiber scans still prevent promotion. Independent local replay (synthetic diagnostic). The mean penalty fell from 290.75 to 142 lines. The detector missed all four double tips and raised one false alarm in 60 clean scans. Independent synthetic check. Spacing detected all four double tips on each panel. Seven false alarms among 60 clean scans on replay gave a 20.80% upper confidence bound, above the 5% requirement. Independent synthetic check. Both split and spacing detected all four double tips. Split triggered six false alarms on 60 clean scans versus zero for spacing. The one-sided 95% upper risk bounds were 18.79% and 4.87% respectively, against a 5% limit. One premature call accounted for 733 of the 815 penalty lines for split. Independent synthetic check. Joint detection had zero false alarms in 60 clean scans, with a one-sided 95% upper limit of 4.87%. All methods missed the same weak double tip. The median penalty was 19 lines for joint versus five for split. Independent synthetic replay. Persistent detection found all eight weak double tips with zero false alarms on 60 clean scans. It missed three of four gradual events. Split detected all four. Synthetic replay. Persistence detected seven of eight doubles with no false calls on 60 clean scans. An alarm 17 lines before onset disqualified it independently of provisional spacing results. Review 119 found zero clean alarms in 60 scans. Both methods missed one double and the median penalty rose from five to nine lines.

Last review [33](../../archive/swarm/karla-reports/reviews/33.md) · negative.

## Scoring

Minimize mean and median lines after onset. Early or missed alarms pay the remaining lines. Clean-scan false alarms must stay at or below 5%.

## Data and access

The Auburn development archive supplied public trace and retrace scans. No untouched validation scans remain. Grading images stay excluded.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-10) · [Submission checklist](../../SUBMISSION.md)

Compare the counts in review 33 with the penalty definition in wear.py. The original run used the first 20 validation entries in manifest order. Reusing these entries would only reproduce the development result.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.10 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Separate missed events by wear type and onset visibility using the saved counts.
2. Compare a causal detector against the original radius rule on permitted training data only.
3. Report early calls, misses, clean alarms and both delay statistics together.

## Delivery requirements

Supply an online detector, delay and false-alarm results, plus secondary geometry and degradation-type outputs.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
