Teodora's S3-b_fused_roma_best: 28 views (tilts 0 to 60 deg in 10 deg steps at rotations 0/90/180/270, 5 kV InLens 512 x 384), her per-task model for S3-b only. Model: RoMa dense matches between neighbouring tilts (24 pairs), triangulated with the stage cameras, points kept where two pairs agree (fuse_roma.py: reprojection 1.0 px, certainty 0.1, vote cell 0.15 um, point cell 0.05 um). Her result: F 0.809, score 0.599 on seed 3 (harness clock).

Her code from branch `teodora/s3-all-tasks` (commit 55bd146, `experiments/S3-b_fused_roma_best/code/`); see `solver.py` for the edits. Her scores were measured on the in-process harness, where computing is free; on the SEM twin the matching and model time count as instrument time.

## Parameters

- `tilts` ("0,10,20,30,40,50,60"): tilt angles in degrees; every tilt is taken at rotations 0, 90, 180 and 270.
- `scanrate` (9): scan rate of the views.

## Needs

The same packages as `solvers/s3_unified` (PyTorch CPU, RoMa, Open3D).
