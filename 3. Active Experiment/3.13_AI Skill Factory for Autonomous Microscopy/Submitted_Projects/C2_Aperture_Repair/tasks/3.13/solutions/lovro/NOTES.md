# 3.13 Skill Factory: just started (not a submission)

* Bench: `python -m mlm3.skills t3.13/skills --seeds 3` (in ext/MLM3_Challenges, root .venv, TEM twin started as in t3.11/NOTES.md).
* The organisers' example `tem_autofocus` passes 2/2 seeds in 7 s (task score ≈ 0.98). Its ±2 µm first search span is
  narrower than the ±3 µm start range: widen it before submitting.
* `skills/center_c2_aperture.py` (spot centred with beam shift, spread beam centred with the aperture) **does not work yet**:
  0/3 seeds. In the twin the spread beam's walk is apE·w plus an intensity-shift term (`S.ishift`, default 2000, engine/core.py:599),
  so nulling the walk leaves the aperture about 60 µm off. One twin unit is 20 µm (column.py:76), so the 0.01 threshold is 0.2 µm.
  A different observable is needed (e.g. the aperture-edge clipping of the spread disc, column.py:149).
* `eucentric_height`: port `sol.eucentric` from t3.11 (walk at α ± 0.5°, −30 µm defocus, 21.5 kx; < 0.05 µm in 6–13 s).
* `find_particles` and `raster_count`: not started.
* `dev_run.py TASK SEEDS` runs one skill against the truth check; logs go in `logs/`.

## Dec 16 afternoon: raster_count, find_particles findings, Kaggle

- raster_count: focus at 200 kx (contrast curve is flat at 21.5 kx), spread beam (brightest even setting), then
  -3 µm defocus (in focus Au particles have ~no contrast), one 4096 px frame at 21.5 kx, multi-scale LoG
  (2-6 nm), robust z > 10, 12 nm separation, holes masked (>3.5 % brighter, dilated 17 nm).
  Detector vs truth in the imaged frame: +1..+6 %. Bench: 3/4 seeds (41-44, one tile), 48-72 s.
- Camera: asking 256 px returns a 512 px frame -> use im.shape, not the asked size.
- Stage: calibration section (instruments/talos_f200x_calibration.yaml) moves the picture 0.84±0.12 of each
  asked move (hidden), +7-17 nm backlash on reversal. The view offset accumulates over the twin's life (seen
  from (58,-645) to (-2100,+500) nm). raster_count passes anyway because density varies only ~±7 % (201-248).
- find_particles is scored in absolute specimen coordinates (match <= 0.5 d_eq + 5 nm), so with calibration on it is
  hit-or-miss. With TEM_TWIN_CALIBRATION=off the remaining offset is defocus x beam tilt: specimen at
  eucZ -36 µm gave (124, 63) nm. Fix: run eucentric height + focus first.
  Populations within 3 µm: MgO cube (d_eq ~36), Au sphere (~10), ZnO rod (aspect 5 in 3D, d_eq ~27);
  size = volume-equivalent diameter -> classify shape, convert (cube 1.24 a; rod (1.5 d^2 L)^(1/3)).
- Kaggle: kaggle/push.py push|status|fetch (private notebooks, user blovro). Runs: s100 (old 4-tile
  raster_count), s103 and s106 (single-tile).

## Dec 16 evening: C2 aperture solved, find_particles parked

- center_c2_aperture (new): the twin's beam centre near the C2 crossover moves linearly with intensity:
  walk = J * apertureOffset + b (engine/core.py model(): apE*walk*zc plus 0.8/0.6 * ishift * (bright - XO)/100,
  ishift fixed 2000). Nulling the walk (concentric expansion, the old skill) parks the aperture ~60 um off.
  The skill measures the walk slope from small beams at crossover +-0.02 (beam tracked and re-centred with beam
  shift; acquisition at 8.3 kx first), measures J with two 2 um aperture probes, and steps until slope = b.
  b factory-calibrated with the aperture centred by truth trilateration (cal_c2.py): seeds 5, 7, 18 ->
  (1.204,.714) (1.195,.710) (1.138,.710); skill uses the mean (1.179, .712). Local: 7/8 pass, 51-61 s.
- find_particles: detector/classifier fine (1024+4096 frames at 14 kx, 1.7 nm/px; cube sqrtA/0.90, sphere
  sqrtA/1.31, rod minor/0.69), image-to-stage directions from two registered stage moves (no mirror; the
  rotation is magnification-dependent with calibration on: 276 deg at 21.5 kx, 356.5 at 8.3 kx; ~3.5 deg with
  calibration off). Blocker: the imaged area sits 100-250 nm from the stage position and moves with the
  objective defocus setting (and with z); even after removing it only 50 % of detections are within 10 nm.
  With the stage calibration on (default, and the bench) the hidden stage error adds um. Parked at F1 ~0.
