# Preliminary dataset: S2-a focus stacks (tin balls), seed 3

Two focus stacks of the same field, in the frame-set format of `INTERFACES.md` (`meta.json` + `frames/NNN.png` + `truth/`).
Both load with `acquisition/stacks.py::load_set` once the frames from the Drive are in place.

| set | frames | step | range (height above stub) | instrument time |
|---|---|---|---|---|
| `S2-a_seed3_step2.79um` | 6 | 2.79 um (0.5 x depth of field 5.57 um) | +12.0 ... -1.9 um | 32.8 s |
| `S2-a_seed3_step1.0um` | 15 | 1.0 um (about 5 frames within one depth of field) | +12.0 ... -1.9 um | 81.9 s |

Common settings: task S2-a (tin balls), 15 kV, 40000x, pixel 12.2 nm, InLens, aperture 20 um, 2048 x 1536, 8-bit.
Detector **brightness 46, contrast 46** (default 50/50 clipped 10.6% of pixels to white; 46/46 clips 1.2%).
Frames are listed highest point first; `wd_mm` in `meta.json` is the working distance for each frame.

Extra information (not part of the contract) is in `acq_extra.json` next to each `meta.json`: brightness, contrast, depth of field,
heights in um, and the official notebook baseline score on that stack.

`truth/height_um.npz` is the true height map (um, relative to the stub, float32, 1536 x 2048) from the twin. It exists for practice seeds only.
Do not use it inside code that is meant to be scored (`docs/TEAM_SERVER.md` rule).

`previews/` has contact sheets of the frames and the working-distance / height maps from our current estimator.

## First numbers (development only: one seed, tuned on this seed, not held out)
| set | our score | in-focus | height RMS | notebook baseline |
|---|---|---|---|---|
| 2.79 um | 0.157 | 1.00 | 465 nm | 0.044 |
| 1.0 um | 0.153 | 1.00 | 449 nm | 0.051 |

The finer step does not help the current estimator (band-pass focus energy, Gaussian peak fit, edge-aware smoothing of the height map)
and costs 2.5x the instrument time. The weak spot is the large smooth ball tops (no texture), not the step.

## Where the frames are
The frames and `truth/` (about 55 MB) are NOT in git: they are on the shared Drive (link in Slack). Put them next to each `meta.json` to get the full frame sets.

## Script

`reconstruction/s2_depth_from_focus.py` turns a frame set into the all-in-focus image, the working-distance map and the height map (no microscope needed):

```
python reconstruction/s2_depth_from_focus.py <set_folder> --out <out_folder> [--truth <set_folder>/truth/height_um.npz]
```

It is a command-line script, not the `reconstruction/s2.py::reconstruct(frames, meta)` function from `INTERFACES.md`. Wrapping it in that signature is the next step.
