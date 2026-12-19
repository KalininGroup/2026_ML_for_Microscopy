# 1.16 · SPARE low-exposure SEM recovery

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L262-L276) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Paused** · [Fabijan](../../team/FABIJAN.md) · P2 · unknown effort · Preliminary

Reconstruct a patterned film from fewer microscope frames and outline its defects.

[Baseline](../../tasks/1.16/baseline) · [Data](../../tasks/1.16/data) · [data-access-a notes](../../shared/data-access-a/BASELINE.md)

**Local evidence** · Team anpit scored 95.41/100 on Pattern 1 with one 500 V frame (team record: submission 25). At the 17 December audit the public board listed anpit eighth. No anpit row appeared on the Pattern 2 board.

The team Pattern 1 solver estimates the repeating stripe profile from declared inputs and searches for defects in the residual. Team notes report local similarity of 0.985 against a five-frame proxy and detection on all 11 frames. The original M5 laptop baseline and the separate Karla/mini experiments used generated films. The independent synthetic review missed 30/30 weak defects. Historical worker limits included no downloads, four simulated frames, 12 lead starts, 45 compute minutes and six review starts. Improvement on all six low-voltage frames was a team promotion rule. The portal now allows unlimited submissions on both patterns until close.

No independent review in this snapshot.

## Scoring

Pattern 1 requires structural similarity of at least 0.88 and pooled defect F1 of at least 0.80, with a four-pixel matching radius. Pattern 2 scores every valid completed submission, with an eight-pixel matching radius. Both reward image and defect-shape recovery and lower exposure. Count all frames used for selection, calibration or alignment toward the eight-frame maximum per field.

## Data and access

The authenticated portal releases six 500 V and five 1 kV frames per Pattern 1 field, and seventeen 1 kV frames per Pattern 2 field. The team account on Frane’s computer has unlocked Pattern 2. Organizer starter code and the synthetic sample package are public. No real Frame Library export was verified in the inspected Karla task directories. Preserve the private real input manifest, frame slots and practice data provenance. The Karla worker finished intake with zero real frames. Both frame libraries and Frane’s latest solver remain outstanding.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-16) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.16 --details`. [Replay files and scope](reproduction/)

**Original run notes**

Run `python3 spare_pattern1_v1.py --inputs inputs.json --output prediction.zip` on the Pattern 1 frames from the portal. It needs only NumPy. The older synthetic example is spare16.py. The archived comparator at local packaging commit 26d8e44 reproduced the organizer synthetic center [120, 76] using slot 1 and separately slot 3. Its relationship to submission 25 is unverified.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.16 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Recover Frane’s latest solver with dependencies and run command, both Frame Libraries with original inputs.json and slot-ordered stacks, the textured practice archive with manifest, and submission 25 source revision and exact 500 V slot.
2. Extend Pattern 2 first and show the private matched-crop review with frame declarations and disjoint-subset checks.
3. Replay Pattern 1 second and prepare the pinned source and frame declaration for Frane’s portal handoff.

## Delivery requirements

Provide runnable source with run.py at the root of the ZIP and declare exact frame slots by voltage. The output supplies a float32 reconstructed image per field and defect points in [x, y] coordinates. For the final entry provide the pattern-labeled submission ID, matching code commit, project description and demo video.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
