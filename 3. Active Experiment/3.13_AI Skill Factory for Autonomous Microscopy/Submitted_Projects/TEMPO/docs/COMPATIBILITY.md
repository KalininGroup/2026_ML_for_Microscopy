# Benchmark compatibility

Inspection date: **2026-12-17** (network access to GitHub from the integration environment).

## Profiles

| Profile | MLM3_Challenges | EDMORE | Role |
|---|---|---|---|
| `pinned-d6834ac` | `d6834ac13f300287f8173b1e04aa4e862eebc360` | `82263a15a1d7be477c970e7fa24680b154ec2aea` | historical benchmark of **every** V4/V5 measurement |
| `public-2286959` | `22869598d4662abd09d95ef509d1f6e68bbcf054` (2026-12-17 00:02 +01:00) | `aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae` (2026-12-17 00:04 +01:00) | public `main` at inspection; **jury deployment not confirmed** |

Both are installed by `./setup.sh` (`upstream/` and `upstream/public/`), selected with `--profile pinned|public`
(default `public`), and recorded in every live result (`profile`, `upstream_commits`). The historical benchmark is
never silently replaced.

## What changed between the profiles

MLM3 commits after `d6834ac` that touch 3.13: `32a3b28` (prepare: same start for a seed whatever ran before; defocus
readback 0), `0a7f657` (C2 starts with the beam on the C2 lens axis), `99312bf` (calStage warning). EDMORE after
`82263a1`: PR #12 `twin.state calStage` reset, PR #14 optional non-eucentric beta tilt (default off), SEM-only changes.

| Item | pinned | public main | Effect on our skills |
|---|---|---|---|
| Task list, thresholds | 5 tasks; 50 nm / 0.5 µm / 0.01 / F1 0.6 / 15 % | unchanged | none |
| Score | success ÷ (1 + mean s / 300), mean of 5 | unchanged (`evaluate` byte-identical) | none |
| Start state | inherited from previous task; `twin.randomize` only for height/C2 | reset per task: stage z = 0, no tilt, calStage cleared, beam controls default, level *slight*, objective on eucentric plane | verified: focus 18/18, height 18/18, raster 12/12 |
| Defocus readback | ≈ true defocus | **0 at start** (arbitrary zero) | autofocus uses relative steps: 18/18 |
| Height error | 2–15 µm (archived starts up to −73 µm) | 5–15 µm either sign | 18/18 |
| C2 aperture | twin start-up fixed intensity shift 2000 nm/unit | level *slight*, `ap = 1`, **`cax = 0`** → `ishift = None`, centred aperture = zero walk | **V5 0/9 → V5.1 24/24** |
| Camera, vendor API, wheels | AutoScript client 1.17.0 / core 1.3.0 | unchanged wheels | none |
| Dependencies | requirements.txt | unchanged for 3.13 | none |
| New tasks | — | none for 3.13 (STEM autofocus still announced only) | none |
| Runtime restrictions | vendor calls + numpy/scipy/skimage, no `twin.*`, no LLM/network | unchanged | static check passes |
| README guidance | — | "check with `--seeds 5 --first-seed 100`" | we keep our own seed policy (dev 1–60) |

`compat/check_upstream.py` re-checks all of this against whatever `main` is when you run it and writes
`results/compat_report.json` (markers: C2 `cax 0`, `reset_defocus`, `calStage`, level *slight*, score formula, five
thresholds, twin calStage support, start-up intensity shift).

## C2 physics (EDMORE `engine/core.py`)

Beam position at the specimen includes `apE · walk · zc` (aperture offset × crossover distance) and, when
`ishift` is a number, `(0.8, 0.6) · ishift · (bright − XO)/100`. When `ishift is None` it instead includes
`L.cax · c2_off_axis · (bright − XO)/100`. The pinned grader never sets a misalignment level, so the start-up
`ishift = 2000` stays and every aperture position carries a fixed (1600, 1200) nm/unit walk (image Y reversed →
(+1600, −1200)). The public grader applies level *slight* with `cax = 0`; `apply_level` sets `ishift = None` and
`misalign_column` puts the beam exactly on the lens axis, so the walk is `G·(x − x*)` only.

**Identifiability.** On both twins `walk(x) = G(x − x*) + b0`. A single session cannot separate `b0` from `x*`:
moving the aperture changes only the first term. Retracting C2 would expose `b0` (no aperture → no `apE` term) but the
vendor API refuses (`Aperture mechanism C2 is not retractable`). Magnification range (LM), spot size and C2 size
scale both terms the same way in the model. So in TEM mode the target is a property of the benchmark revision, not something a
skill can infer at run time (a STEM-mode alternative is tested below). We therefore (a) measured it per profile on the factory side with truth, (b) ship the
value documented by the official README for public main, (c) keep the other value as a one-file alternative.

## Measured evidence (live twin, 2026-12-17)

| Skill / profile | pinned | public main |
|---|---|---|
| V5 C2 `1539fa41` | 9/9 (+ 18/18 V5 integrated) | **0/9**, ends 0.2858–0.2866 |
| V5.1 C2 `e9feabb6` | 0/9 | **60/60** (all development seeds 1–60; 24/24 in the first study), ends ≤ 0.0010 |
| Unchanged V5 files (autofocus, height, raster) | 18/18 each (V5 sessions) | **60/60** each, seeds 1–60 |
| vendor auto-centering only (diagnostic) | 0/3 | 0/3 |
| Calibrated centred-aperture walk (nm/unit) | (1600.4, −1203.4) | (−1.3, 0.7) |
| Calibrated gain (nm/µm) | (+350, −350) | (+350, −349) |

Files: `experiments/tempo_20261217/runs/pub_*/result.json` (seeds added later the same day), `experiments/compat_20261217/runs/*/result.json`, `.../calibration/*.json`, `.../c2compat_live_run*/record.json`,
`results/compat_runs.csv`.

## Recovery, bounds and rollback (unchanged from V5)

The V5.1 file keeps V5's safeguards: vendor auto-centering then beam centering; six intensities with complete-disc
checks; median pairwise slopes; up to 3 corrective iterations with a convergence test (step < 0.11 µm); per-step
bound 9 µm and total travel bound 10 µm; one recovery at a wider field after a clipped disc; full rollback of
aperture and beam shift on any exception; magnification, intensity and screen always restored.

## Can a skill tell the two revisions apart at run time? (tested 2026-12-17)

The argument above covers TEM images only. The twin's STEM model drops the fixed intensity shift, and the centre
of the Ronchigram disc moves with the aperture offset, so we tested that route before giving up on it.
`experiments/tempo_20261217/c2_adaptive/probe_stem.py` (factory side, development seeds 1 to 3, reads twin truth
only to score the idea) prepares the C2 task, switches to STEM, records the disc centre at four aperture positions,
calibrates the disc motion per micrometre from its own moves, and extrapolates to the position where the disc
would be centred.

| Profile | Start metric | Residual if the Ronchigram estimate were used | Limit |
|---|---|---|---|
| public `2286959` | 0.29 to 0.34 | 0.091, 0.187, 0.097 | 0.01 |
| pinned `d6834ac` | 0.55 to 1.26 | 1.58, 3.20, 2.14 | 0.01 |

The disc centre also contains the hidden projector offset and the rotation-centre error, which we have no
independent way to measure to the required accuracy. The method is 9 to 300 times too coarse. We did not build a
skill on it. We also rejected a selector that tries both targets and guesses which twin it is on: that would be
benchmark detection, not microscopy.

**Decision.** `skills/` carries the V5.1-public C2 file, which matches the current public grader and its README
("the aperture that stops the beam from moving with the intensity is the centred one"). We could not obtain a
statement from the organisers about which revision will be scored. The V5 file is kept in `releases/V5/`. If the
evaluation uses `d6834ac`, replace one file: `cp releases/V5/skills/center_c2_aperture.py skills/` and run
`./FINAL_VERIFY.sh --freeze`.

**Calibration assumptions of the shipped file.** Walk target (0, 0) nm per unit intensity; gain 348 nm/µm with
image Y reversed (measured 350 on both twins); six intensities from 0.434 to 0.524 at about 10 000x on the screen
camera; convergence when the step is below 0.11 µm. Public `main` was re-checked at the same commits
(`2286959`, `aaf8d5f`) on 2026-12-17.

## Local compatibility test

```bash
./setup.sh                  # both profiles
./FINAL_VERIFY.sh --compat  # C2 A/B on both profiles + all five tasks on public main (seeds 1-3)
python3 compat/check_upstream.py   # did main move again since 2026-12-17?
```
