# s3_topview_baseline

Idea: the floor for S3. Look at the region from the top (0 deg tilt) only. A coarse pass of small frames finds the
WD at which the field is in focus (the WD read-back is a few µm off). Then a fine focus stack covers the relief. The
sharpest frame per pixel, refined by a parabola between neighbouring frames, gives the height. `heightmap_mesh` turns
the height map into a mesh in the stage frame (`angle_deg=image_angle_deg(twin)`). It cannot see the sides of
particles or anything under an overhang, so recall stays limited.

Parameters:

- `store` ("1024 * 768"): frame size of the fine stack.
- `field_factor` (1.3): field width over the region width.
- `aperture_um` (60): S3 has no aperture rule. A larger aperture gives a smaller depth of field, so the height from
  focus is finer.
- `n_coarse` (7) and `margin_um` (8): the coarse pass, 512 x 384 frames over the relief plus this margin.
- `n_frames` (9): frames of the fine stack.
- `relief_um` (0 = the task default: S3-a 0.6, S3-b 10, S3-c 6, S3-d 1.2, from the specimen table of the challenge).
- `window_px` (15): sharpness window. `mesh_step` (2): every n-th pixel goes into the mesh.

Typical instrument time on the harness: see `docs/EXPERIMENTS.md`. Cost: none (no LLM).

Run it:

```sh
python -m bench.run --solver s3_topview_baseline --tasks S3-d --seeds smoke
```
