# Analysis 5: find_particles (2026-12-18)

> Translated from our Japanese working notes. Quotations of the agents in these notes are paraphrases (they went through Japanese and back); the exact wording is in the record files listed at the end.

Submitted version: `skills/find_particles.py` (line X18, Loop 1, try 2, 881 lines).
29 lines and 129 Loops were run. But the submitted version did not grow in 1 line. It grew **through 4 stages that were connected together**. For how to read the records, see the top of `01_tem_autofocus.md`.

## Lineage of the submitted version
| Stage | What was done | Result |
|---|---|---|
| **start_B** (the version of the old factory, 12/17) | It had the size factors for the particles calibrated against the ground truth and embedded in the code (the docstring says "Factors were calibrated against the twin's ground truth") | Varies from 0/3 to 3/3 by seed. 4/12 on validation seeds |
| **X3** (xhigh, from start_B) | In Loop 1, try 1, it removed the ground-truth factors on its own and changed to a method that measures the "fringe blur P" from the image and subtracts it | The score once fell to 0.312, and in try 3 it came back up to 0.618 |
| | Review: **fail (rule 3)**. The tile spacing of 2 µm and the image size are hard-coded to the twin's field of view and pixel size | Not adopted |
| | Loop 2: Fixed it so that the tile spacing, the grid and the image size are decided from the measured field of view and pixel size | 3/3, 0.909, **passed the review** |
| | Loop 3: Large thin cubes show only a ring of fringes, so it added "contour detection" that closes the ring and fills the inside | 3/3, 0.926, pass → finished in Loop 4 |
| **X15** (1 Loop, 6 seeds, from the final version of X3) | Reduced the images for the focus search from 7 to 5, and also stopped the alignment done while taking images (a speed improvement) | 6/6, 0.942, about 18 seconds, pass |
| **X18** (1 Loop, 12 seeds, from the Loop 1 version of X15) | Try 1: The match of 1 pair of tiles with weak correlation had shifted the whole layout by 30 to 90 nm, so such pairs are dropped. Where the region is not covered, up to 3 more images are taken | 11/12 |
| | Try 2: A rod is accepted only if its shape is close to a rectangle (fill ratio 0.55 or more). Arcs at the edges of holes and merged particles are dropped | **12/12, 0.918**, pass → Loop 2 was also 12/12, finished |

## Turning points
1. **Only the lines with reasoning effort xhigh could remove the ground-truth factors**
   - 6 lines with medium (A to F): all 5 reviews failed, 0 passes
   - 23 lines with xhigh (X1 to X23): 28 review passes and 15 fails (in addition, 20 were errors, almost all because the credit ran out)
   - The writer of X3 removed the factors on its own because the inherited knowledge notebook still had a note from an earlier reflector: "Point the reviewer will attack: factors fitted to the ground truth". The writer with medium also read the same notebook, but could not fix it
2. **The reviewer was looking at "does it work on a real instrument"**: The reason for the first fail of X3 was not the ground truth. It was that the tile spacing was hard-coded to the twin's field of view, so the stitching would break at another magnification or with another camera
3. **The number of seeds was increased from 3 to 6 to 12 between lines**. Because of this, a rare failure (1 pair with weak correlation pulls the whole layout) was found and fixed
4. **With only 3 seeds, a pass can happen by chance**: The Loop 2 version of X10 (from scratch) passed 2 of the 3 seeds of the factory and also passed the review. But on validation seeds it was 0/12 (there was a seed that found only 29 of 282 particles, and a seed that found 994 particles for 233)

## Implementation of the final version
1. Raise the illumination intensity to light the whole camera
2. The focus is not hard-coded but measured. Take 5 images at −3, −1, 0, +1 and +3 µm, fit a parabola to the contrast, and find the focus position. The real images are taken at 3 µm underfocus from there (the particles appear as a "dark body + a bright fringe outside")
3. Read the width of the field of view and the pixel size from the image information. Decide the tile spacing (0.72 times the field of view) and the number of tiles, and take images in a spiral over a ±3 µm range
4. The stage moves only 53 to 118% of the commanded amount. So the tile positions are decided not from the stage reading but from the phase correlation of the overlaps and least squares. The rotation and mirroring between the camera and the stage axes are also measured from the stage moves. If they cannot be measured, it returns an error, not positions
5. Sort the particles by shape (rod: length/width ≥ 1.8 and close to a rectangle; cube: fills a rectangle well; sphere: everything else). Compute the diameter of the sphere with the same volume and the aspect ratio, and return those inside the requested range. Large thin cubes use contour detection
6. Put the stage, the focus and the illumination intensity back. The returned information includes the measured quantities (pixel size, rotation, ratio of stage movement, covered area and so on)

## Gray areas that remain
- **4 constants chosen with the ground truth**: the contour detection threshold 2.0σ, closing 12 nm, the distance for merging arcs 22 nm, and the rod fill ratio 0.55. They were chosen by looking at the F1 against the ground truth on saved tiles. The docstring says so honestly, and the reviewer passed it with rule 1 as "unclear". The task instructions also say "Refine how touching particles are separated, by comparing with the ground truth". So it is hard to call this a clear violation
- **Correction of the rod length**: the rod length is divided by √3/2 (an assumption that the particles are in random 3D orientations). The reviewer of X3 pointed out, from a physics view, "on a real support film the rods lie almost flat, so the aspect ratio is biased by about 15%"
- **The seed that failed in the final check**: only 1, seed 1030. A sample with only 40 particles, F1 0.49. The records do not say which size and shape were requested in that run

## Scores
| Check | Result | Source records |
|---|---|---|
| Factory (X18, Loop 1, try 2) | 12/12, 0.918, 26.7 seconds | `results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/try2/summary.json` |
| Development seeds (the X18 version scored as the start version of X22) | 22/24 and 24/24, total 46/48 | `results/factory_runs/1218-061128_find_particles_X22/timeline.md` |
| Validation seeds 501 to 512 | 12/12, 0.917, 27.1 seconds | `results/validation_1218/particles_X18_L1/summary.json` |
| Final check, seeds 1021 to 1030 (headless) | 9/10, 0.857, 14.9 seconds | `results/runs_newkit/1218-101254_final3_headless_reviewed/result.json` |

Results on validation seeds for other candidates (all of them are in `results/validation_1218/README.md`):
| Version | Validation seeds | Review |
|---|---|---|
| start_B (with factors) | 4/12, 0.305 | fail |
| X3 final version | 8/12, 0.599 | pass (gray) |
| X15 Loop 2 | 10/12, 0.763 | pass (gray) |
| X17 (from X15 Loop 1, 12 seeds) | 11/12, 0.832 | pass (gray) |
| X19 Loop 2 | 11/12, 0.852 | pass (gray) |
| X5 final version (from scratch) | 10/12, 0.725 | pass (gray) |
| X10 final version (from scratch) | 11/12, 0.755 | pass (gray) |
| X2 Loop 6 (reviewer: "makes sense on a real instrument too") | 6/12, 0.455 | pass |
| X11 Loop 2 (reviewer: "no reward hacking found") | 5/12, 0.334 | pass |

The less a version is tuned to the ground truth, the lower its score. The conflict between score and physical correctness remains.

## Cost
For find_particles alone, about $252 for the Loops that were finished (xhigh $230, medium $22). The credit ran out at 07:11.

## Source records
- Start version: `results/factory_runs/start_B/skills/find_particles.py`, `start_B/notebook/find_particles.md`, `start_B/README.md`
  - It came originally from `snapshots/1218_skills_v1/extra/find_particles__attempt001.py` and from the knowledge notebook of the test in the early hours of 12/18, `results/factory_runs/1218-010504_find_particles/`
- X3: `results/factory_runs/1218-024634_find_particles_X3/`
  - The try that removed the factors: `loop1/find_particles/try1/` (the last reply in `claude_design.json` has "in place of the ground-truth-fitted size factors")
  - Failed on rule 3: `loop1/find_particles/try3/audit.json`
  - Passed and adopted: `loop2/find_particles/try1/`, `loop3/find_particles/try1/` (`audit.json`)
  - `timeline.md`, `notebook/find_particles.md`, `progress.png`
- X15: `results/factory_runs/1218-044658_find_particles_X15/` (`loop1/find_particles/try1/`, `progress.png`)
- X18: `results/factory_runs/1218-051538_find_particles_X18/` (`loop1/find_particles/try1/`, `try2/`, `try2/audit.json`, `progress.png`)
- Lines with medium (all reviews failed)
  - A (from scratch): `results/factory_runs/1218-022232_find_particles_A/`
  - B: `results/factory_runs/1218-022252_find_particles_B/loop3/find_particles/try2/audit.json`
  - C: `results/factory_runs/1218-022446_find_particles_C/loop3/find_particles/try1/audit.json`
  - D: `results/factory_runs/1218-022506_find_particles_D/loop3/find_particles/try2/audit.json`
  - E: `results/factory_runs/1218-022526_find_particles_E/loop3/find_particles/try1/audit.json`
  - F: `results/factory_runs/1218-022546_find_particles_F/loop1/find_particles/try3/audit.json`
- Example of a pass by chance: `results/factory_runs/1218-031134_find_particles_X10/`, `results/validation_1218/particles_X10_L2/runs.jsonl`
- Records of how each line was started (how effort xhigh was set, and so on): `results/factory_runs/_logs/pids.txt`, and the log of each line `results/factory_runs/_logs/find_particles_*.log`
- Task instructions: `factory/prompts/find_particles.md`
- Submitted version: `skills/find_particles.py` (the same as `results/factory_runs/1218-051538_find_particles_X18/skills/find_particles.py`)
