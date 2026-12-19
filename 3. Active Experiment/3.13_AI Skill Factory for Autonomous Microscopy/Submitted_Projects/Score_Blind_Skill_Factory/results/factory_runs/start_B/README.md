# Starting point of line B (made 2026-12-18 02:20)

Line B of the 12/18 run continues from the best versions known before the run (`run_parallel.sh` with `FROM=` this folder).
Line A starts from scratch. Nothing here was written by hand: every file is an earlier factory output.

| task | skill taken from | known result on the new kit |
|---|---|---|
| tem_autofocus | `skills/` (12/16 submission) | 10/10, 4.9 s (headless, seeds 1011-1020) |
| eucentric_height | `skills/` (12/16 submission) | 10/10, 2.4 s (headless, seeds 1011-1020) |
| raster_count | `skills/` (12/16 submission) | 10/10, 1.7 s (headless, seeds 1011-1020) |
| center_c2_aperture | `results/factory_runs/1218-003909_center_c2_aperture/skills/` (adopted after review) | 3/3, 4.8 s (development seeds) |
| find_particles | `snapshots/1218_skills_v1/extra/find_particles__attempt001.py` | 3/5, 23.0 s (seeds 501-505) |

`notebook/find_particles.md` is the notebook of the 12/18 test run `1218-010504_find_particles` (copied when it ended).
