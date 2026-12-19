# 2.5 · Fast TEM image simulation

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L508-L520) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P0 · high effort · Replayed gain

Generate a seamless atomic-resolution TEM image from a specimen description while reducing simulation cost.

[Data](../../tasks/2.5/data) · [Research](../../tasks/2.5/research) · [mlm3-physics notes](../../shared/mlm3-physics/BASELINE.md)

**Local evidence** · Frozen generator scored 0.39803 on 170 released frames across 17 specimens, gaining 0.06722 over the fixed full-frame baseline with one reserved realization per specimen. On fresh organizer CLI simulations the generator scored 0.3847 versus 0.3426. Both evaluations were private.

Object resolution improved for seven of 14 applicable types, tied for six and fell slightly for silver nanoprisms. Across ten FeOx object windows the median resolution cutoff rose from 0.0566 to 3.0725 inverse nm. Seams crossed the threshold on 23 replay frames versus 19 for the baseline. Median end-to-end generator time was 11.34 s versus 53.24 s for multislice. Median paired speedup was 2.06×. Peak generator CUDA allocation was 0.336 GB. The secondary cubic baseline gained zero on 17 local simulator cases. Historical context: Earlier Karla and Slavica experiments used local simulation, four film-only calibration patches and synthetic controls. Full-frame 0.33875 versus tapered 0.33862 established no object-resolution gain. The old CPU limits, GPU restriction and four-patch scope were internal. The earlier conclusion that NOMAD files were inaccessible is superseded.

[Current restart brief](../../tasks/2.5/RESTART.md) · Pre-restart review [38](../../archive/swarm/karla-reports/reviews/38.md) · negative. Earlier gain [06](../../archive/swarm/karla-reports/reviews/06.md) still stands. Credit applies only to the replayed comparison.

## Scoring

The 17-specimen score combines particle and crystal resolution, film spectrum and a seam penalty. Report time and peak memory per 1024 × 1024 image.

## Data and access

Slavica retained, hashed and decoded all 13,600 listed NeXus patches across 17 specimen types. Fresh downloads matched all 2,064 cached files. The organizer advertised 54,400 patches. The live roster lacked the other 40,800 and contained no secondary-track pairs.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-5) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 2.5 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the Slavica atomic-tem-generation project, open runs/20261217T184636Z/REPORT.md, generator.zip, metrics/comparison.csv and source/intake.csv under the same run. Independent reconstruction from the original files reproduced all 510 frozen outputs. Hillclimb confirmed both replay scores.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.5 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The runnable generator, per-specimen metrics, first review and seam close-ups are ready for owner review.

## Delivery requirements

Private generator package with per-specimen results, matched timing and peak memory. Organizer evaluation remains outstanding.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
