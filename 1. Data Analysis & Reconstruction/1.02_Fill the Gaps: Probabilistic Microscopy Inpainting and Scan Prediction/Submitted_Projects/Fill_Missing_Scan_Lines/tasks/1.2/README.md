# 1.2 · Fill missing scan lines

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L16-L34) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P0 · medium effort · Replayed gain

Reconstruct missing SICM measurements, quantify uncertainty and compare fixed and adaptive line selection on real sequences.

[Baseline](../../tasks/1.2/baseline) · [Solutions](../../tasks/1.2/solutions) · [Results](../../tasks/1.2/results) · [Data](../../tasks/1.2/data) · [Research](../../tasks/1.2/research) · [recon-a notes](../../shared/recon-a/BASELINE.md)

**Local evidence** · On two held-out sequences (103 frames), adaptive scanning beat the best of four fixed schedules in 55 of 56 comparisons using current-frame reconstruction, with a mean gain of 1.7 dB. All measured pixels were preserved.

With linear interpolation, adaptive scans using 21.6% and 12.8% of lines matched 50% uniform sampling on the two sequences. With previous-frame reconstruction adaptive lost eight of 14 comparisons. On 121 held-out images and 18 masks, U-Net averaged 37.28 dB versus 34.37 for linear. Nominal 90% intervals covered 69% to 80% in replay. The archived baseline had previously scored all 590 images. The restart froze its method before held-out evaluation. Historical evidence: On 31 frames in eight historically exposed sequences at 75% measured rows, adaptive scheduling raised error by 2.65% with local reconstruction and lowered it by 14.14% with temporal reconstruction. The earlier smoothing gain on 24 images came with worse texture. The 250 ms cutoff, synthetic targets and run caps applied to earlier experiments.

[Current restart brief](../../tasks/1.2/RESTART.md) · Pre-restart review [01](../../archive/swarm/karla-reports/reviews/01.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Measure error, peak signal-to-noise ratio (PSNR), structural similarity and correlation on missing pixels. Preserve measured pixels and check calibration, texture and scan cost.

## Data and access

Karla holds the complete organizer release, 590 image entries in Zenodo 24306933. Use the organizer starter kit and its masks. Group related acquisitions across splits and identify duplicates. RESTART.md records the archive path and checksum.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-2) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.2 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the Karla sicm-fill-the-gaps project, follow README.md and review/final/REVIEW.md. runs/final/compare_heldout_a_b.txt reports exact agreement between two runs on 23,072 replay rows and 8,712 static rows. The archived 590-image baseline reproduced at 37.88 dB.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.2 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The runnable package, held-out acquisition results, uncertainty maps and cost curves are ready for owner review.

## Delivery requirements

Provide runnable software, reconstructed images, uncertainty maps, a next-frame policy, held-out acquisition results and scan-cost curves from the organizer SICM release.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
