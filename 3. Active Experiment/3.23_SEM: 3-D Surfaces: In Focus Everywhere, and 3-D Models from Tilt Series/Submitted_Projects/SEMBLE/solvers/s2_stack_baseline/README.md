# s2_stack_baseline

Idea: the S2 focus stack of `acquisition/run_s2.py`, called unchanged. Frames at a regular WD grid over the
specimen's height range, the sharpest frame per pixel gives the image and its WD gives the height. The last frame is
grabbed at the median WD, because `score_s2` scores the last grabbed frame.

Parameters:

- `step_factor` (default 1.0): WD step in units of the task's depth of field. Smaller means more frames.

Typical instrument time on the harness, seed 3: S2-a 33 s (6 frames), S2-d 77 s. Cost: none (no LLM).

Run it:

```sh
python -m bench.run --solver s2_stack_baseline --tasks S2-a --seeds smoke
```
