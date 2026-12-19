# 3.24 · SEM resolution, sampling and dose

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L965-L977) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P0 · low effort · Replayed gain

Produce one correctly resolved and sampled gold-on-carbon image per virtual SEM condition as quickly as possible.

[Baseline](../../tasks/3.24/baseline) · [Solutions](../../tasks/3.24/solutions) · [Research](../../tasks/3.24/research) · [Lovro](../../tasks/3.24/solutions/lovro) · [mlm3-physics notes](../../shared/mlm3-physics/BASELINE.md)

**Local evidence** · Lovro reports 36/36 passes at 0.933. Independent replay of an earlier policy scored 0.777 on 30/30.

On the synthetic camera, refit passed 1059/1080 versus 1005 for parabola. The equal-time sensitivity check stayed positive on both blocks. An independent replay gave 212/216 versus 202. Changing the blur law reduced the advantage to 265/270 versus 263, with two net losses in condition C and a paired interval spanning zero. No general camera advantage is established. The earlier single estimate beat the example on all ten additional seed groups. Repeating uncertain estimates added time. Lovro’s three-condition score uses different practice seeds. A matched comparison must charge both preliminary images and the final scan. Synthetic replay improved 0.694 to 0.777. The earlier interval included no gain. Retain the control until the effect replicates consistently. S1 uses a fresh twin with drift and stage errors, scores the last frame and stops timing at solver return. The wall limit is 1,800 seconds. The time factor uses 60 seconds. TwinProbe is excluded. Independent local replay (synthetic diagnostic). Split acquisition passed 331 of 360 cases against 343 for the parabola control. Independent synthetic check. With identical costs and 18 probes, split readings passed 488 of 540 cases against 493 for averaged readings. Independent synthetic check. The shorter sequence saved 0.36 seconds per image but passed 231 of 540 cases versus 494 for averaging and 511 for parabola. Independent synthetic check. The shorter scan saved 0.12 seconds per image and passed 478 of 540 versus 481 for average and 500 for parabola. Independent synthetic replay. The 17 probes saved 0.12 seconds and passed 474 of 540 cases. All 66 failures exceeded diameter limits. With 17 probes, 297 of 540 passed versus 486 with averaging. All 243 failures exceeded diameter limits. Of those, 195 also missed contrast and 233 reached the correction limit. The 17-probe refit passed 540/540 synthetic conditions versus 508 with parabola. One final center clamp passed. Residual error improved 1.716× at the timing ceiling. Generalization beyond the assumed camera model remains open. With additional synthetic aberration, refit passed 211/216 versus 203 for parabola. The equal-time advantage remains uncertain. Three of five diameter misses had final center clamps.

Last review [07](../../archive/swarm/karla-reports/reviews/07.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Passing images score 1 / (1 + simulated seconds / 60). Failures score zero. Probe diameter must meet target, pixel size must lie between one third and one half of target, and contrast-to-noise must reach five.

## Data and access

GeminiSEM S1 practice conditions cover 2, 4 and 10 nm targets. Review 07 covers seeds 3 and 71–80. Lovro reports seeds 1–12.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-24) · [Submission checklist](../../SUBMISSION.md)

Use review 07 for the independent single-estimate comparison. In Lovro’s t3.24 branch compare the three task groups in eval_S1-a_S1-b_S1-c.json, retaining failures in the denominator.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.24 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Recompute pass and time contributions for each condition.
2. Compare search and final acquisition time on matched practice groups.
3. Check allowed readbacks and worst-case resolution, sampling and contrast margins.

## Delivery requirements

Package the image-only tool with permitted probe-current readback and condition-level timing evidence. Document failures and keep secret seeds untouched.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
