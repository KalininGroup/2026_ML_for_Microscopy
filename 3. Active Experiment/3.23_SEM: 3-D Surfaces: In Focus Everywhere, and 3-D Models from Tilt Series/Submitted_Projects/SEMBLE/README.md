# Challenge 3.23: GeminiSEM 3-D surfaces (S2 height maps, S3 3-D models)

Our team's entry for challenge 3.23 of the Machine Learning for Microscopy Hackathon 3: SEM 3-D surfaces, in focus
everywhere (S2) and 3-D models from tilt series (S3). The organizers are Christoph Koch, Manish Kumar and Meng Zhao
(HU Berlin), and the challenge spec is
[MLM3_Challenges/sem_3d_surface](https://github.com/christophys/MLM3_Challenges/tree/main/sem_3d_surface).

We enter all eight tasks, S2-a to S2-d and S3-a to S3-d.

## The hand-in: `solution.py`

[`solution.py`](solution.py) defines the two functions the organizers' `evaluate.py` calls:

- `solve_s2(session) -> dict(image=..., focus_wd_mm=..., height_um=...)`: the all-in-focus image, the WD in mm (as
  SmartSEM reports it) at which every pixel was recorded, and the height map in µm. The last frame grabbed is the
  task field.
- `solve_s3(session, out_path)`: writes the 3-D model of the region of interest to `out_path` (PLY point cloud, µm,
  region frame).

Each task runs one fixed solver. `solution.py` picks it from `session.task`:

| Task | Specimen | Solver (name in our app) | Folder |
|---|---|---|---|
| S2-a, S2-b | tin balls | S2 Tin Balls | [`solvers/s2_tin_fast`](solvers/s2_tin_fast) |
| S2-c, S2-d | silk paper | S2 Silk Paper | [`solvers/s2_cd_liza_diameterj`](solvers/s2_cd_liza_diameterj) |
| S3-a to S3-d | spheres, cubes, fracture, pollen | S3 3D | [`solvers/s3_unified`](solvers/s3_unified) |

Our web app runs the same solver for each task (`server/app/presets.json`). A test
(`bench/tests/test_exam.py`) fails if `solution.py` and the app disagree.

### Rules of the run, and how we meet them

- **Microscope access:** only the SmartSEM calls on `session.twin` (`Get`, `Set`, `Execute`, `Grab`, stage moves),
  plus `session.goto_region`, `pivot_mm`, `roi_um`, `task`, `seed` and `clock_s`. No truth calls, and nothing from
  the harness's internals. Written for option A, the SEM twin, which the final evaluation uses. S2-a, S2-b and S3 also
  run on option B (the harness). S2-c and S2-d do not: they set `AP_BRIGHTNESS`, which the harness refuses.
- **Aperture (S2):** `solution.py` puts in the 20 µm aperture before every S2 solve and refuses any setting below
  20 µm during the solve. Afterwards it checks the aperture and restores it if needed, so an S2 run never ends below
  20 µm.
- **Nothing is trained during the evaluation:** S2 uses no learned model at all. S3 uses the published pretrained
  RoMa matcher (with its DINOv2 backbone) as it is. Its weights are downloaded on the first run, and we train nothing.
- **No LLM:** the solution never calls a language model, and `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` are not
  read.
- **Time limit:** every seed finishes well inside the 1.5 h limit (see [Timing](#timing-per-seed)).

## Methods

### S2-a, S2-b: tin balls (S2 Tin Balls)

Classical image processing, no learning. A scan of InLens frames at small frame size finds the focus on the carbon
substrate. On S2-b the stigmators are set from five images. The substrate is a plane from focus. The balls are
modelled as full spheres (the twin's tin balls are spheres), and their outlines come from the summed aBSD signal:
sub-pixel contours, arcs split where balls touch, least-squares circles. S2-a takes one survey frame at 1/2.5 of the
magnification, so the balls cut by the border of the task field are seen whole. The task frame is grabbed last at the
fastest scan rate. Details: [`solvers/s2_tin_fast/README.md`](solvers/s2_tin_fast/README.md).

### S2-c, S2-d: silk paper (S2 Silk Paper)

Classical image processing, no learning. Over the paper's 60-70 µm of relief it takes a sparse InLens focus stack, a
full SE2 focus stack and the four aBSD quadrants at one WD. The all-in-focus image takes its pixels from the SE2 stack,
and the aBSD slopes constrain the height map from focus. S2-c uses 5 SE2 focus planes and two InLens images at +5°
tilt. S2-d uses 17 SE2 planes, with two-scale focus and per-detector confidence. Then a substrate correction for the
open pores: the largest-WD InLens frame is segmented with
DiameterJ-style statistical region merging (SRM, Q = 25). The floor height from the dark pore pixels fills each pore,
spread inside the pore mask with MorphoLibJ 3-4 chamfer distances (0.70 µm on S2-c, 0.35 µm on S2-d). Details:
[`solvers/s2_cd_liza_diameterj/README.md`](solvers/s2_cd_liza_diameterj/README.md).

### S3-a to S3-d: tilt series (S3 3D)

One code path for all four specimens. It takes 28 views at 5 kV, InLens, 512 × 384: tilts 0 to 60° in 10° steps,
each at rotations 0, 90, 180 and 270°, with the region re-centred and re-focused by `goto_region` after every stage
move. While the stage moves to the next view, the RoMa dense matcher matches neighbouring tilts. The matches are
triangulated with the stage cameras (the stage geometry from the challenge spec) and fused by voting across views. A
sphere model is fitted only where the data show spheres. The result is a PLY point cloud in µm, region frame. Details:
[`solvers/s3_unified/README.md`](solvers/s3_unified/README.md).

## Installation

Tested with Python 3.12 on Linux (Ubuntu 24.04).

```sh
# 1. The organizers' repository (mlm3) and EDMORE (the SEM twin), as the challenge README describes
git clone https://github.com/christophys/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE          # main, v0.4.2 or later, with PR #13
export EDMORE=$PWD/EDMORE
pip install -r MLM3_Challenges/requirements.txt

# 2. This repository
git clone <this repository> team && cd team
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` pins the versions we ran with. S3 needs `torch`, `romatch` and `open3d`. The CPU wheel is enough,
and a CUDA build of the same torch version works too. The first S3 run downloads the RoMa and DINOv2 weights (about
1.5 GB) into the torch cache. To fetch them in advance, run any S3 seed once.

## Running it as the organizers do

From the `MLM3_Challenges` folder:

```sh
python sem_3d_surface/evaluate.py --solution ../team/solution.py --task S2-a --seeds 3 7 12 --fresh-twin
python sem_3d_surface/evaluate.py --solution ../team/solution.py --task S3-a --seeds 3 --fresh-twin
```

Each seed runs in its own process. The deliverables and `<task>_results.json` go to `eval_out/`.

## Hardware we used

- **Laptop:** Intel Core i3-1215U (8 threads), 15 GB RAM, no GPU. All S2 development and most S3 runs.
- **Team server:** a cloud VM with 4 vCPUs (AMD EPYC 7713), 8 GB RAM, no GPU. It runs the SEM twins and our web app.

### What a seed needs

| | Memory at peak (measured) | Notes |
|---|---|---|
| SEM twin (EDMORE) | over 3 GB on S2-d | a twin capped at 3 GB was killed while rendering S2-d's 2048 × 1536 frames |
| Our S2 solution process | under 3 GB | |
| Our S3 solution process | 3.5 to 5.5 GB | killed at a 3.5 GB cap, ran to the end with 5.5 GB (RoMa and its DINOv2 backbone) |

**Please allow at least 6 GB for the twin and 6 GB for the solution, so 12 GB per seed. 16 GB RAM is
comfortable.** No GPU is needed: everything was measured on CPU. With a CUDA GPU (we have not measured its memory use), RoMa
runs on it and S3's instrument time drops, which raises the S3 score. Disk: about 1.5 GB for the RoMa and DINOv2
weights in the torch cache.

## Timing per seed

The organizers' clock (`t` in the score) on the SEM twin, practice seeds, CPU only:

| Task | Time per seed | Practice score (organizers' scoring) |
|---|---|---|
| S2-a | 26-41 s | 0.52-0.71 (seeds 1-4) |
| S2-b | not measured separately (same solver as S2-a) | 0.52-0.68 (seeds 1, 4) |
| S2-c | 109 s | 0.01 (seed 800) |
| S2-d | not measured yet | not scored yet |
| S3-a to S3-d | 5-10 min | 0.52-0.78 (seed 6); S3-a seed 3 through this `solution.py`: 0.71 (599 s) |

Every measured seed stays far below the 1.5 h wall-clock limit. The first S3 run on a machine also downloads the
weights (about 1.5 GB) before it starts.

## Repository map

| Path | What it is |
|---|---|
| `solution.py` | The hand-in: `solve_s2`, `solve_s3` |
| `solvers/` | One folder per solver: `solver.py` (entry point) and a README with its method and results. The three above are the ones the hand-in uses. The others are earlier or alternative solvers we compared |
| `acquisition/` | Shared microscope routines: focus stacks, stage moves, the silk-paper acquisition |
| `reconstruction/` | Shared reconstruction code: height from focus, ball model, meshes |
| `bench/` | Our evaluation bench: seed split, `python -m bench.eval`, exam mode through the organizers' `evaluate.py` |
| `server/`, `client/` | Web app (FastAPI and a Vite client) to run any task on a twin and look at the result in 3-D |
| `infra/sem-server/` | Setup and deploy scripts for the team server |
| `docs/decisions/` | Design decisions (ADRs), e.g. 0005 evaluation procedure, 0006 exam mode |
| `research/` | Experiments and notes that did not go into the hand-in |

## Tests

```sh
python -m pytest bench/tests
(cd server && python -m pytest)
```

## Credits

- Challenge, SEM twin and scoring: Christoph Koch, Manish Kumar and Meng Zhao (HU Berlin), `mlm3` and EDMORE.
- RoMa (Edstedt et al., CVPR 2024) via `romatch`; DINOv2 (Oquab et al., 2023).
- DiameterJ (Hotaling et al., 2015) and MorphoLibJ (Legland et al., 2016) for the silk-paper pore segmentation ideas;
  SRM via `dpm-srm`.
