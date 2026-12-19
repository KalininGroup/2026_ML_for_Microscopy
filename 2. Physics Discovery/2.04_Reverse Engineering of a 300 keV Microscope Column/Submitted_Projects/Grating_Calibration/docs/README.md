# Full L1 differential camera candidate

Research candidate for challenge 2.4; no entry has been submitted. The entry point returns all 18 L1 estimates, positive one-sigma uncertainties, canonical well/coarse/not verdicts and total acquisitions. The default is the transferred differential baseline; known-tilt augmentation is experimental.

Tested dependencies: Python 3.12.14, numpy 2.3.5, scipy 1.17.0, numba 0.68.1, llvmlite 0.50.0, h5py 3.16.0, PyYAML 6.0.3. Use an isolated environment.

External sources, not bundled:
- https://github.com/ben-mengz/EDMORE at 82263a15a1d7be477c970e7fa24680b154ec2aea
- https://github.com/christophys/MLM3_Challenges at 7043f1dde98d5efa0c4d75bc4a541c51acc56750

These are different repositories. The wrapper re-exports the same EDMORE oracle, client, server and scorer. Its README recommends EDMORE main, whose checked HEAD equals the pinned revision.

In a prepared environment, start a fresh practice server:
```bash
export EDMORE=/absolute/path/to/EDMORE
export PYTHONPATH=/absolute/path/to/MLM3_Challenges
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m mlm3.column_oracle.server --level L1 --seed 3 --host 127.0.0.1 --port 8790 --budget 68
```

In a second terminal, from this archive:
```bash
python source/run_candidate.py --edmore-root "$EDMORE" --wrapper-root /absolute/path/to/MLM3_Challenges --url http://127.0.0.1:8790/call --seed-label 3 --variant both --output run3
```

Both records 68 images, fits both variants, validates JSONs and freezes hashes. Default --variant baseline records 40. All holdout captures count. A fresh zero-acquisition job and new output directory are required. The public reset control does not reset the hidden instance or noise stream.

Omit --seed-label to read documented public info() metadata. Replay existing features using --features-dir run3/features and a new output directory; report all original acquisitions.

Only after freezing, optional practice evaluation:
```bash
python source/evaluate_frozen.py --edmore-root "$EDMORE" --wrapper-root /absolute/path/to/MLM3_Challenges --run-dir run3
```

This invokes the official CLI once per frozen variant, retaining aggregates only. It refuses repeated evaluation and retries after uncertain outcomes. No evaluation feeds fitting.

For an organizer endpoint replace --url and supply --auth-env NAME if required. Header name/prefix are configurable. Set credentials securely outside saved commands. Local header authentication passed; actual remote authorization remains unverified. No remote organizer service was contacted.

The exact three transferred baseline scripts remain unchanged in baseline/. Their legacy local collector main functions are retained for provenance but not invoked: the entry point imports only unchanged centroid/angle helpers. Unknown instances are measured through the official client. Predictions use our own public nominal models. Truth/private endpoints are blocked.

Uncertainty floors and small predictive holdouts do not establish calibrated parameter coverage. See the measured report. Submission and reuse eligibility remain the coordinating participant's responsibility.

Optional diagnostics after freeze (these never fit or score):
```bash
PYTHONPATH="$EDMORE/vendor/talos-twin" python source/tilt_prediction_check.py --run-dir run3
python source/camera_edge_check.py --run-dir run3
```
The first compares both frozen variants on repeated half-amplitude tilt frames; the second checks the outer sensor border. Neither discards frames. They require the original run directory and refuse overwriting existing diagnostic files.

Use --team "your team name" to set submission metadata before validation and hash freezing. This does not change estimates. The tested generic team name remains the default.

For a future authorized contest run, choose one variant per level/seed and supply the actual team label. The both mode is for validation and comparison, not two independent team submissions. The program never sends a submission. Follow the organizer's final instructions for the single team/task entry and include comparisons in its writeup.

The optional scorer helper refuses seed labels outside public practice 0–999. Evaluation of a secret run belongs to the organizers; fitting and schema output do not require scorer access.

The fixed control commands can be independently reproduced without a practice client or camera data:
```bash
PYTHONPATH="$EDMORE/vendor/talos-twin" python source/derive_tilt_controls.py --output known-input-derivation.json
```
This uses only specimen coordinates of our separate public NominalModel and does not change the frozen experiment. In the executed check the derived commands matched the fixed constants exactly.

Frozen reserved-seed outcome: baseline/tilt official total was 0.472/0.458 on 29 and 0.405/0.327 on 31, each counting 68 collected images. The new camera observable improved its heldout predictions but lost parameter accuracy. Keep baseline as the primary candidate; tilt is an explicit negative-result research option. No retuning on those seeds occurred.
