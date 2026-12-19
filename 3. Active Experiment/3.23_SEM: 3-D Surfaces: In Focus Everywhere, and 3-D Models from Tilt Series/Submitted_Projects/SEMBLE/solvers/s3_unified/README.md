Teodora's S3 unified pipeline, one code path for all four S3 samples: 28 views (tilts 0 to 60 deg in 10 deg steps
at rotations 0/90/180/270, 5 kV InLens 512 x 384), RoMa dense matches between neighbouring tilts while the stage
moves, triangulation with the stage cameras and vote fusion, then a sphere model only where the data show spheres.

Her code, copied from branch `teodora/s3-semtwin-fast` (commit 074fc38, `experiments/S3_unified/code/`), with three
edits for the solver rules: two comments reworded, and `solution.py` writes its PLY itself instead of importing the
twin's `scene3d` (same ASCII point-cloud layout).
Her README there has the method and results (organisers' evaluator, SEM twin, CPU: score 0.52 to 0.78 per task on
seed 6, 5 to 9 min instrument time). `solver.py` only adapts `solution.solve_s3(session, out_path)` to the app.

## Parameters

- `tilts` ("0,10,20,30,40,50,60"): tilt angles in degrees; every tilt is taken at rotations 0, 90, 180 and 270.
- `scanrate` (9): scan rate of the views.

Matcher resolution follows her environment variables `S3_COARSE` and `S3_UPSCALE` (CPU defaults 280 and 0.5).

## Needs

`pip install -r solvers/s3_unified/requirements.txt` in the server's environment (PyTorch CPU, RoMa, Open3D). The
first run downloads the RoMa and DINOv2 weights (about 1.5 GB) into the torch cache. RoMa on CPU needs a few GB of
memory, so run one S3 unified job at a time.
