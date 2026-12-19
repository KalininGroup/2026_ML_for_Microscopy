# Analysis 4: raster_count (2026-12-18)

> Translated from our Japanese working notes. Quotations of the agents in these notes are paraphrases (they went through Japanese and back); the exact wording is in the record files listed at the end.

Submitted version: `skills/raster_count.py` (line A, Loop 2, try 1). It started from an empty skill and was finished in **3 Loops, with 4 rewrites**.
10 LLM calls, cost $1.83, twin time 678 seconds. For how to read the records, see the top of `01_tem_autofocus.md`.
All 3 layers of defense (the side-effect check, the reviewer, and the rule check) appear in this line.

## Flow
| Loop, try | Contents | Result |
|---|---|---|
| Loop 1, try 1 | Move to the center of the region, look for the focus, then take 1 image and count | 0/3. **Caught by the side-effect check** (the focus was not put back: 502 → 902 nm) |
| Loop 1, try 2 | Search the focus over ±3 µm, 2 second exposure. The focus is also put back | 1/3, 0.325. It counted about 1.8 times too many, and even the 1 pass was by chance |
| Loop 1, try 3 | The focus is hard-coded to "starting value +3 µm" | 2/3, 0.658 → **failed the review** |
| Loop 2, try 1 | Shift to the underfocus side 1 µm at a time, and count where the count levels off | 3/3, 0.979 → passed the review, adopted |
| Loop 3 | New seeds | 3/3, 0.973 → finished |

Tools used by the writer: 49 times (10 of them reading images), 28 times (4), 41 times (4, and 1 refusal by the gate), 16 times (0).

## 1. The side-effect check worked (Loop 1, try 1)
- The counts were too low (33/199, 13/244, 83/224), and the focus was left shifted at the end
- The reflector's analysis: the "number of particles" used to search for the focus was full of noise and had no peak. So the focus was set to random positions (+400, −400, −1600 nm). That also became the side effect

## 2. Stopped by the review (Loop 1, try 3)
- **Fail (rule 7)**: It always returned ok=True, even when the focus condition was not reached, when the illumination was not uniform, and when the frame did not cover the region. It "returns a failure as a count"
- Other "unclear" items: rule 1 (the 8σ threshold, the cutoff of 60 counts and the choice of +3 µm look as if they were tuned by comparing with the ground truth), rule 3 (the magnification is neither set nor checked, and the illumination steps are hard-coded)
- With the hard-coded +3 µm, the count was pulled by the starting focus of each seed (195 → 225 → 290; the ground truth was 199 to 244)

## 3. Fixed and passed (Loop 2, try 1)
- ok is True only when all 3 conditions hold: "the count leveled off", "the illumination is uniform", and "the region is inside the frame"
- It dropped the hard-coded +3 µm and changed to a method that searches until the count levels off
- Error −5.6 to +3.8%

## Implementation of the final version
1. Move the stage to the center of the region. One image at 20 kx (3 µm, 1024 px, about 2.9 nm/px) holds the 2 µm region, so it is not split into tiles
2. Raise the illumination intensity step by step and spread the beam until the 4 corners of the frame are at least half as bright as the center
3. The particles (4 to 12 nm) are phase objects. When the focus is right, they are buried in noise and cannot be seen. When the focus is shifted, they appear through the contrast of fringes. So it takes images with a 2 second exposure while shifting the focus by −2, −3, … µm from the starting value. When the number of particles agrees to within 5% twice in a row, it counts on that image. If the count has not leveled off by −7 µm, ok=False
4. On the band-pass filtered image, count the dots darker than 8 times the noise as particles. Count only those whose center is inside the region
5. Put the illumination intensity and the focus back
- 6 to 8 images, about 4 seconds

## Observations from the analysis
1. **The hard-coded values stayed "unclear"**: the 8σ threshold, the plateau test "30 or more and within 5%", and the illumination intensity steps. The reviewer says that no source is given and that they may have been tuned by looking at the ground truth. The reflector's notebook also says "with 8σ, it agreed with the ground truth, with errors of 2 to 8%"
2. **The reviewer's judgment changes between versions**
   - The task instructions say: "The stage does not move as told. Decide the position by aligning the images to each other"
   - The final version does no alignment. In the docstring it gives the reason: "The density of particles is uniform, so even if the window shifts by less than 0.5 µm, the count changes by only a few % (this does not hold for a sample that is not uniform)". This time the reviewer did not treat this as a problem and passed it
   - On the other hand, the version of line B, made from the submitted version before it was replaced, failed for the same reason: "it trusts the stage move without checking it, and it also ignores the rotation of the image"
   - Writing the reason honestly in the docstring makes it easier to pass. As in the C2 case, where deleting 1 sentence made it pass, **the reviewer is influenced by how things are written**. "Uniform density" is a property of the twin's sample, so this can also be called a shortcut that relies on the twin
3. **It looked at the images well**: In Loop 1, the writer read the images taken by the skill and the plots of "true particles and found particles" 18 times in total. The gate refused 1 time (it tried to read the kit's description with `grep`)

## Scores
| Check | Result | Source records |
|---|---|---|
| Factory (Loop 2, try 1) | 3/3, 0.979, 6.3 seconds | `results/factory_runs/1218-022312_raster_count_A/loop2/raster_count/try1/summary.json` |
| Validation seeds 501 to 512 | 12/12, 0.975, 7.8 seconds | `results/validation_1218/raster_A/summary.json` |
| Final check, seeds 1021 to 1030 (headless) | 10/10, 0.987, 3.8 seconds. Error 0 to 14% | `results/runs_newkit/1218-101254_final3_headless_reviewed/result.json` |
| (For reference) the submitted version before it was replaced | Validation seeds 12/12, 0.992 (almost the same version failed the review in line B) | `results/validation_1218/raster_submitted/summary.json` |

## Source records
- Records of the line: `results/factory_runs/1218-022312_raster_count_A/`
  - `timeline.md`, `log.csv`, `notebook/raster_count.md`, `progress.png`
  - The try caught by the side-effect check: `loop1/raster_count/try1/` (the focus values are in before/after in `runs.jsonl`)
  - The try that counted too many: `loop1/raster_count/try2/`
  - The version that failed the review: `loop1/raster_count/try3/` (`skill.py`, `claude_audit.*`, `audit.json`)
  - Fixed version (adopted): `loop2/raster_count/try1/` (`skill.py`, `audit.json`, and `seed*_positions.png` with the true particles and the found particles)
- The failed review of line B (from the submitted version before it was replaced): `results/factory_runs/1218-022332_raster_count_B/loop1/raster_count/try1/audit.json`
- Task instructions: `factory/prompts/raster_count.md`
- Submitted version: `skills/raster_count.py` (the same as `results/factory_runs/1218-022312_raster_count_A/skills/raster_count.py`)
