# Five TEM skills: what was tested and what came out (17 Dec 2026)

**The submitted skills are in `skills/`.** They use vendor calls, numpy, scipy and scikit-image, and no language model at run time. Simulator only; nothing was tried on a real microscope.
<!-- RERUN: this paragraph may change -->
**They are not purely the factory's output.** `find_particles` was changed and `raster_count` rewritten by a coding agent afterwards. `HISTORY.md` gives the origin of each skill.
**Sections 1 and 3 were measured on older versions. Only section 2 measures the submitted one.** In section 1, "changed" means find_particles as submitted and raster_count with stored camera axes.
Score per skill = pass rate / (1 + mean seconds / 300); the total is the mean of five. The computer was shared with other jobs, so pass/fail is reliable and times are approximate.

## 1. Factory version against changed version (frozen, run once, same seeds)
Data: `results/final_401_428.jsonl`.

| skill | specimen | seeds | factory | changed | median error or F1 | seconds per run |
|---|---|---|---|---|---|---|
| raster_count | gold 8 nm (the task) | 401-420 | 19/20 | **20/20** | 5.2 % -> 2.8 % | 56 -> 28 |
| | gold 20 nm, never developed on | 421-428 | 0/8 | **8/8** | 305 % -> 1.0 % | 48 -> 18 |
| | FeOx | 421-424 | 0/4 | **4/4** | 190 % -> 2.8 % | 45 -> 20 |
| | mixed powder | 421-424 | 0/4 | **4/4** | 183 % -> 3.4 % | 52 -> 21 |
| find_particles | mixed powder (the task) | 401-420 | 12/20 | **20/20** | F1 0.65 -> 0.85 | 58 -> 64 |
| | MgO on lacey carbon, never developed on | 421-426 | 0/6 | 0/6 | F1 0.23 -> 0.26 | 104 -> 109 |

All 8 factory failures of find_particles ask for 40-120 nm compact particles. These seeds drew that request 8 times in 20 (about 3 expected), so 12/20 understates the factory version. The other three skills are unchanged; a check on development seeds 301-303 gave 9/9.
An independent check of this version with the organisers' own scorer passed 25/25 on seeds 601-605, score 0.946 (`results/independent_601_605.txt`).

## 2. Last change: raster_count measures the image axes
The tested version above had the image angle (-96.26 degrees) and mirroring stored as constants. The submitted one measures them in every run with two 1.5 um stage moves. The stored values remain only as a last resort, and the result says when they were used.
The acceptance rule (`runner/RULE.md`) was written before the change. Both versions were then frozen and run once, alternating, on unseen seeds (`results/acceptance_701_714.jsonl`, checked by `runner/judge.py`):

| | stored axes | **measured axes (submitted)** | rule |
|---|---|---|---|
| raster_count, seeds 701-714 (10 gold, 4 other specimens) | 14/14 | **14/14** | not fewer: met |
| median error, largest error | 2.4 %, 6.2 % | 2.0 %, 7.0 % | |
| mean seconds per raster_count run | 22.6 | 29.1 | |
| total score, five skills, seeds 701-705 | 0.945 | **0.942** | at most 0.01 lower: met |

- The measurement succeeded at the first try in all 14 runs; the last resort was never used.
- It costs time, not accuracy: raster_count alone scores 0.918 instead of 0.939 on 701-705. The other four files are identical, so differences there are timing noise.
- **What it is good for:** a camera that is turned or mirrored differently. Test on development seeds 321-324, images turned by 90 degrees or mirrored, 8 runs per version:

| | stored axes | measured axes |
|---|---|---|
| fresh simulator, submitted file (`views_submitted.jsonl`) | 7/8, errors up to 19 % | 8/8, errors up to 5.1 % |
| after a long session, file before its last fix (`dev_turned_mirrored.jsonl`) | 2/8 | 8/8 |

- So on a fresh simulator the pass rate hardly shows the difference: the gold is spread so evenly that counting the wrong square often still passes. It shows where the particles are uneven, as near the edge the stage had drifted to in the long session.
- The last fix: one development run had fallen back to the stored values, so a length limit was loosened and the second try corrected. This was before the acceptance test.
- The simulator builds up a hidden stage offset over long sessions (3.6 um after about 60 runs). The acceptance test therefore began on a fresh start.

## 3. Comparison with a teammate's independent skills, seeds 501-510
| skill | factory version | teammate | remark |
|---|---|---|---|
| tem_autofocus | 10/10 | 10/10 | |
| eucentric_height | 10/10 | 10/10 | |
| center_c2_aperture | 10/10 | 0/10 | the start state changed after they calibrated; **10/10 when it is restored** |
| find_particles | 6/10 | 0/10 | they list it as unsolved |
| raster_count | 10/10 | 7/10 alone | 1/10 inside the first full run, not explained |

Totals: factory version 0.87, teammate about 0.47, or about 0.64 with the old aperture start state. Times come from a quieter and a busy run, so these are approximate. The changed skills were not run on these seeds.

## Known weak points
- Lacey carbon: find_particles fails (0/6), because the strands are as dark as the cubes. raster_count was not tested there.
- Gold below about 5.5 nm is partly missed. Needles-only and nanoprism specimens were not tested with the new versions.
- raster_count trusts the start focus. In the independent check, shifts of -1.0 to +0.3 um kept errors under 5 %; +1 um gave up to 10 % (limit 15 %). That was tested before the last change.
- Two size factors in find_particles and one contrast limit in raster_count were fitted on simulator development seeds (301-324).
- Some Fourier transforms use all processor cores for a moment.

## Mistakes made on the way
- Two development batches briefly shared the simulator with another job; the affected runs were discarded. No final or acceptance test was affected.
- In the first round the simulator used up to 10 GB for some seconds. It was then started with `runner/twin_lowmem.py`, which gave bit-identical images in every comparison made.

## Files
See `README.md`. Names and personal paths were replaced in copied text files. `factory.py`, `bench.py`, `live.py` and `twin_two.py` now take folders and ports from options or environment variables; their tests and prompts are as they were run.
