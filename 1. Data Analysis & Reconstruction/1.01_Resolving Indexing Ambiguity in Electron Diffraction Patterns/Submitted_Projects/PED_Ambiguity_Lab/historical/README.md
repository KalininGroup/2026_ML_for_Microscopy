# Historical 28-stage development archive

These source files are preserved as historical research artifacts, not as a
single installable package. They assume their original folder names and
intermediate files. Do not execute them from this folder without the correct
original context. The portable app is pedambiguity/, independently tested.
See the English report for methods and cautions.

- legacy_steps_01_19/: early source scripts including 09b and the viewer.
- batch20–batch28: later experiments, aggregate summary JSON and notes.
- actual_*.py: intermediate distortion/calibration experiments.
- reciprocal_summary.json: aggregate cell geometry and theoretical
  sensitivity; acquisition note from the supplied challenge.

For exact Step 28 reproducibility, extract the separate
Aspirin_Private_Reproduction.zip in a private directory. Its root has the
original script/data folder layout; run the commands in batch28/README.md.
It includes derived geometric/intensity input snapshots, CIF and original
plot pixels, so it is not intended for publication. Raw archive raw.zip
is not duplicated; it is only required for rerunning stages that read raw
images. An earlier complete from-raw rerun depends on prior intermediate
files and tool versions; not all early stage intermediate states are packaged.
The source scripts for all numbered stages are included as an audit trail.

Do not replace historical results with results of the portable pipeline.
Frame IDs are in the original benchmark ordering, never assumed to match
arbitrary uploaded ZIP or BLO frames.
