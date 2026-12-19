# S2 tin balls: ball model and stigmator from images

Author: Petar (with Claude). Status 2026-12-16: development seeds only for S2-b, held out for S2-a seeds 9-12.

## What it does
S2-a and S2-b show tin balls resting on a flat substrate. Focus carries no height signal on the big balls, so the heights come from geometry:

1. `focus.py`: the frozen S2-a focus pipeline (DoG focus energy, log-parabola peak, edge-aware smoothing). It gives the substrate level.
2. `ball_model.py`: the aBSD sum image A+B+C+D shows the balls as bright discs. Packed discs, a sub-pixel circle fit, a shading self-calibration on the fully visible balls, and a fit for balls cut by the image border (normal lines, rim contour, radius from the rim profile). Height = substrate + R + sqrt(R^2 - d^2) inside each ball.
3. `pipeline.py`: `stig_estimate` (S2-b only) picks the stigmator from 5 images (settings (0,0), (+-6,0), (0,+-6)) at the substrate focus: paraboloid fit of the log gradient energy, clamped to +-6. `height_map` runs steps 1 and 2 and shifts the map into the stig (0,0) frame, because the stigmator moves the image and the truth is in that frame.
4. `frozen_j.json`: the settings. Frozen 2026-12-16 16:24:53. Older freezes (frozen_g, h, i) are listed in docs/EXPERIMENTS.md.

No truth is read anywhere in this package. Truth is used only by the scorer.

## Acquisition it needs
- InLens focus stack, 15 um span anchored on the scouted surface, about 5 frames (S2-a: every 3rd frame of a 1 um stack; S2-b: 1.2 um step).
- aBSD segments A, B, C, D at one height (mid height of the stack), 1024 x 768 is enough for S2-a (Task H, small gain, assumed time model).
- S2-b: 5 extra images at 1024 x 768 at the substrate focus for the stigmator, then the stack at the estimated stigmator.
- `tools/` holds the capture scripts as they ran (reference copies; they need the local `s2tools` package and the MLM3 repo): `acquire.py` (`S2_DETECTOR`, `S2_ABSD` options), `stigsweep.py` (25-point stigmator sweep for development data), `s2b_live.py` (the whole S2-b run on the twin, official score at the end), `run_s2b.sh`.

## Results (details and the failed runs in docs/EXPERIMENTS.md)
| Task | Setting | Seeds | Score |
|---|---|---|---|
| S2-a | InLens + sphere prior (reference) | 9-12 | 0.194 |
| S2-a | ball model (frozen_g), FINAL | 9-12 | 0.509 |
| S2-b | twin baseline at the best stigmator | 1-4 (dev) | 0.096, 0.082, 0.044, 0.033 |
| S2-b | estimated stigmator + ball model (frozen_i) | 1-4 (dev) | 0.649, 0.575, 0.419, 0.181 |
| S2-b | + rim contour and radius cap 15 (frozen_j) | 1-4 (dev) | 0.636, 0.566, 0.412, 0.457 |

The S2-b numbers are simulated for the stigmator step (the stack was captured at the best grid point, which the estimate also picked on all 4 seeds; the in-focus fraction comes from the probe curve there). A live run on the twin and the held-out seeds 5-8 are not in yet.

## Repeat
`PYTHONPATH=. python -m pytest reconstruction/tests/test_s2_ball.py` (synthetic data only). Dependencies: numpy, scipy, opencv.
