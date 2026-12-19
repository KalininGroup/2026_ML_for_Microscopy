# Challenge 3.13: AI skill factory (our hand-in)

| hand-in item | where |
|---|---|
| skills folder (one file per task, AutoScript only, no LLM, no `twin.*`) | [skills/](skills/) |
| the factory: loop, prompts, LLM | [FACTORY.md](FACTORY.md) and the dev tools listed there |
| development logs per task and summary table | [logs/](logs/) (one JSON line per seeded run), [logs/SUMMARY.md](logs/SUMMARY.md) (`python factory_log.py`) |
| one-page write-up | [WRITEUP.md](WRITEUP.md) |
| scores on unseen seeds (official bench, Kaggle CPU) | [kaggle/runs/](kaggle/runs/), notebook [kaggle/skill_bench_kaggle.ipynb](kaggle/skill_bench_kaggle.ipynb) |

## Skills

| skill | method in one line |
|---|---|
| [tem_autofocus](skills/tem_autofocus.py) | contrast minimum on the Ceta, coarse-to-fine (7.2 µm span, ×0.2, ×0.25) with parabola vertex |
| [eucentric_height](skills/eucentric_height.py) | ±0.5° tilt walk, flat-fielded phase correlation, beam spread for an even field, measured at ±30 µm defocus (the better correlation wins), Newton steps on Z |
| [center_c2_aperture](skills/center_c2_aperture.py) | beam-walk slope across the C2 crossover = J · aperture offset + the column's own walk b; J measured, b factory-calibrated |
| [raster_count](skills/raster_count.py) | focus at 200 kx, −3 µm defocus for particle contrast, one 4096 px frame at 21.5 kx, multi-scale LoG, holes masked |
| [find_particles](skills/find_particles.py) | 14 kx frame, image-to-stage directions from two registered stage moves, segmentation, shape class, volume-equivalent size (parked: positions are offset, see write-up) |

## Running

```sh
# twin (EDMORE/vendor/talos-twin, with ext/ next to the task folders as in the top README)
TEM_TWIN_LEAN=1 python -m tem_twin3 --headless
# official bench on unseen seeds
python -m mlm3.skills ../t3.13/skills --seeds 3 --first-seed 100     # in ext/MLM3_Challenges
# factory dev run: prepare, run one skill, print the truth check, append to logs/<task>.log
python dev_run.py raster_count 41,42,43
# the same bench on Kaggle (private notebook; needs the Kaggle CLI and an API token)
python kaggle/push.py push --first-seed 100 --seeds 3 ; python kaggle/push.py fetch --slug mlm3-313-bench-s100
```
