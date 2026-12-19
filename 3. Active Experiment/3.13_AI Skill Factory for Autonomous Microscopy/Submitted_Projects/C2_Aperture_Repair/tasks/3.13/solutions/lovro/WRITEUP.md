# AI skill factory: write-up

**How the factory works.** An LLM agent (Claude Opus 5.5 in Claude Code) runs the loop itself: it drafts a skill,
runs it on EDMORE's TEM twin through the bench's `prepare` and `check` (`dev_run.py`), reads the ground-truth result,
and when a run fails it writes probes that may use the twin's truth (frames with truth overlays, scans of a signal
against the hidden quantity, the twin's source) to find out *why*, then repairs the skill. Constants that only truth
can give are calibrated once on the factory side and frozen into the skill with their provenance (the C2 column
walk, the counting bias). The delivered skills are plain Python with vendor AutoScript calls only. Scoring on
unseen seeds uses the official bench, also as a private Kaggle notebook so several seed batches run in parallel.

**What it found hard** (each was a failed run first, then a probe, then a repair):

* **C2 aperture: the textbook method is wrong on this column.** Moving the aperture until a spread beam expands
  concentrically converges ~60 µm (3 aperture units) off. The beam walk near the crossover is J·offset **+ b**,
  where b is an intensity-dependent shift the column has even with a perfect aperture. The skill measures the walk
  slope with small beams at crossover ± 0.02 (large beams are clipped by the field and bias the centroid), measures J
  with two aperture probes, and drives the slope to b. b was calibrated by centring the aperture with truth (6 columns);
  it varies with the column's response, b = b0 + J·v, so the skill predicts b from the J it measures
  (leave-one-out aperture error 0.015–0.05 µm against a 0.2 µm tolerance; a fixed b gave up to 0.23 µm).
* **Eucentric height: two traps.** The tilt-walk registration locked onto the fixed illumination patch (fixed by
  flat-fielding and spreading the beam), and a −30 µm defocus cancels a +30 µm height error (fixed by measuring at
  both ±30 µm and keeping the better correlation).
* **Raster count: no contrast in focus.** Few-nm Au particles are invisible in focus in bright field; −3 µm underfocus
  gives each a dark disc. Focus is not found by a contrast search when an earlier task left the column misaligned (a
  convergent beam makes the contrast fall monotonically into overfocus): the skill sets the eucentric height (the
  eucentric skill of the folder) and then the objective's eucentric focus, like the microscope's button. Holes in
  the support light up the detector at their rims and are masked.
* **The stage lies, and find_particles pays for it.** With the twin's (default) stage calibration, each move covers a
  hidden 0.84 ± 0.12 of the asked distance, so the imaged area drifts by µm over a session, and the image is rotated
  by a magnification-dependent angle. Raster counting tolerates this (particle density varies only ~±7 % between
  regions). find_particles is scored in absolute coordinates with a 10–35 nm match radius: its detector, size
  classes and self-measured image-to-stage mapping work (after removing the offset, 50 % of detections are within
  10 nm), but the 100–250 nm view offset, which also moves with the objective defocus setting, keeps F1 near 0. We
  report this rather than overfit it.

**Numbers.** Official bench, unseen seeds, Kaggle CPU (about 6× slower than a laptop, which costs time score):

| run (seeds) | autofocus | eucentric | C2 | find | raster | score |
|---|---|---|---|---|---|---|
| s100 (100–102) | 3/3, 52 s | 3/3, 104 s | 0/3 (old) | none | 3/3, 308 s (4 tiles) | 0.418 |
| s103 (103–105) | 3/3, 51 s | 3/3, 105 s | 0/3 (old) | none | 2/3, 149 s | 0.407 |
| s106 (106–108) | 3/3, 51 s | 3/3, 114 s | 0/3 (old) | none | 3/3, 143 s | 0.451 |
| s109 (109–111), new C2 | 3/3, 52 s | 3/3, 108 s | 2/3, 248 s | 0/3 | 3/3, 147 s | 0.524 |
| s112 (112–114), new C2 | 3/3, 49 s | 3/3, 110 s | 3/3, 226 s | 0/3 | 0/3 (focus left 30 µm off by find_particles; fixed after) | 0.432 |
| s115 (115–117), all fixes | 3/3, 51 s | 3/3, 100 s | 2/3, 114 s | 0/3 | 2/3, 114 s | 0.514 |

Locally (Apple laptop), the latest skills take 8 s (autofocus), 14–22 s (eucentric), 20–37 s (raster, 5/5 right
after a randomized column) and 25–30 s (C2, 5/6), which puts the score at ≈ 0.72 (find_particles 0).
Autofocus and eucentric height went 18/18 on unseen seeds; raster_count 8/9.

Development cost (twin time over all skill versions, `logs/SUMMARY.md`): autofocus 1 min, eucentric 3 min, raster
18 min, C2 20 min, find_particles 2 min, plus probes. LLM calls and tokens were not instrumented (one long agent
session); [FACTORY.md](FACTORY.md) lists the repairs per task.
