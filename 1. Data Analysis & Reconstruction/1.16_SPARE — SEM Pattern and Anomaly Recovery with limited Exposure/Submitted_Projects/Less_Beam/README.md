# SPARE: SEM pattern and defect recovery from a single frame

**Team Krillion** · ML for Microscopy Hackathon 2026 · Challenge 1.16 (AISCIA)

Members: Adhishree Lalit, Aliza Shad, Sara Tasnim Rahman

| | Pattern 1 | Pattern 2 |
|---|---|---|
| Score (out of 100) | **100** | **80.24** |
| SPARE submission ID | **#123** | **#303** |
| Frames declared | 1 (500 V, slot 1) | 1 (1 kV, slot 7) |
| Code | [`pattern1/`](pattern1) | [`pattern2/`](pattern2) |
| Method | Physics-based model fit | Patch denoising with a noise-model correction |

The code modules in these directories match the modules in the two final submission archives.
After making the final Git commit, provide its full, unshortened SHA to the organizers with the
pattern-labeled SPARE IDs above. The commit must include both code and the exact input manifests.

![Pattern 2 result](docs/pattern2_result.png)

## Reproduce

Requires Python 3.10 or newer. Smoke-tested with Python 3.13.9 and NumPy 2.4.1. No GPU.

1. Install: `pip install -r requirements.txt`
2. The exact selected public frame for each entry and its manifest are included under
   `pattern1/inputs/` and `pattern2/inputs/`; reviewers do not need a portal login to reproduce
   these runs. Only the two selected frames are included, not the full public collections.
3. Pattern 2 (several minutes; hardware-dependent):

```
python pattern2/run.py --inputs pattern2/inputs/inputs.json --output pattern2/prediction.zip
```

Expected output: [`expected/pattern2_submission.json`](expected/pattern2_submission.json), with defect
points `[285, 7]`, `[216, 55]`, `[287, 155]`, and `[219, 202]`. SHA-256 of the included input
`pattern2/inputs/frames/1kv/textured-public.npy` (same bytes as portal file `1kv/07.npy`):
`ece42e6d19c64fd05252fed4a6638826258a737ad879ccde6a9d16fdeb05dafc`.

4. Pattern 1 (about one second):

```
python pattern1/run.py --inputs pattern1/inputs/inputs.json --output pattern1/prediction.zip
```

Expected output: [`expected/pattern1_submission.json`](expected/pattern1_submission.json), with one
defect at `[44, 40]`. SHA-256 of the included input
`pattern1/inputs/frames/500v/pattern-1.npy` (same bytes as portal file `500v/01.npy`):
`67c62af77825b4c4dad32d3c8529b4f8635e1499c65ba905ed279704a9b9d09e`.

Each output ZIP holds `images/<field>.npy` (the `float32` reconstruction) and `submission.json`
(frame count and detected defect points). The `tools/make_inputs.py` helper can also rebuild an
input folder from a full portal download if desired.

## Method

### Pattern 1: model fit (physics-informed)
1. Combine the declared frames, weighted by their noise.
2. Fit background, stripes and elliptical Gaussian defects by least squares.
3. Use a defect-shape and stripe prior only when a chi-square test shows the frame agrees with it.
4. If the model cannot explain a field, use a general fallback pipeline.

### Pattern 2: single-frame reconstruction
1. Run three guided block-matching filters with different patch heights and average them.
2. Invert the bias caused by clipping noisy intensities to [0, 1].
3. Smooth along the line direction where this agrees with the denoised image.
4. Keep a defect only if a dark break shows in both the input and the denoised image.

## Validation and development
See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) for what we tried, what worked and what failed.

## How many scans informed this result
The submissions run on **one frame each**. Development used more, and we state that openly:

- Pattern 2: all 17 public 1 kV frames were used to check filters and defect detections. Slots 1, 3 and 7 were each scored on their own, along with several multi-frame sets, and settings were chosen from repeated leaderboard scores.
- Pattern 1: checks used 6 frames at 500 V and 5 at 1 kV, and the defect and stripe priors were learned from the public field.

The challenge rules count scans used for calibration or selection, so the declared count of 1 does not describe development.

## Limitations
- Settings are tuned to these patterns. We have not shown that they transfer to unseen fields.
- Pattern 1: priors come from the public field. Rotated or irregular defects are only approximated and faint ones can be missed.
- Pattern 2: assumes horizontal lines, searches only x < 440, and only finds dark breaks. Bright defects would be missed.
- Pattern 2 outputs defect points. Defect shape is carried by the reconstructed image, not by a separate mask.
- No frame alignment in Pattern 2 (the final entry uses one frame).

## Models and AI assistance
No trained neural network is used in either submitted entry. AI coding assistants were used in development: Claude (including Claude Sonnet 5.5) and, for Pattern 1, Freebuff.
