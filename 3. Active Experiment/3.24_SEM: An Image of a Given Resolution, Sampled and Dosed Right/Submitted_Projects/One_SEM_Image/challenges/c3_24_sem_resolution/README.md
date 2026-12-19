# 3.24 One SEM image with the resolution you asked for, in the shortest time

> **In one sentence:** can a program deliver, alone and quickly, one SEM image with the resolution, pixel size and dose asked for? Yes in simulation: under the organisers' final-evaluation rules it passes **120 of 120 new cases in about 2.6 s each (score 0.959; 1 is best)**. **It is faster than a classical sharpness search, not more reliable:** the search also passes 120 of 120, in 8.6 s (0.875). A shorter search comes much closer (0.948 against 0.963). **The dose is enough, but not "just enough":** the images carry 5 to 20 times the electrons that the limit of the task (contrast 5 times the noise) needs. **Nothing is shown for a real microscope.**

| | |
|---|---|
| Status | solved on the organisers' simulator; not tried on a real microscope |
| Data | simulated: gold on carbon, the organisers' model of a GeminiSEM 500 ("option A"), with drift and stage errors |
| Checked by a microscopist of the team | on a real SEM the beam half-angle for a given aperture is known within about 10 % from the manufacturer's tables, and a script can set the centring of the aperture and of the stigmators. Our reading: the fast method could therefore be tried on a real SEM; this was not done. We tested the angle and all other constants 20 % too small or too large (14 and 26 of 30 practice cases pass), not 10 % |

## The problem
One image must have the **resolution** asked for (the diameter holding half of the beam current is at most 2, 4 or 10 nm), a matching **pixel** (one third to one half of that) and enough **dose** (contrast between gold and carbon at least 5 times the noise). Focus error and astigmatism are hidden and differ in each case. The score is 1 / (1 + time / 60 s) if all three hold, otherwise 0.

**Rules** (kit, `sem_resolution_dose/README.md`, "Final evaluation"): three secret seeds per task, drift and stage errors on, a new simulator for every seed, the last grabbed frame is scored, and the program's computing time counts. **Allowed:** every SmartSEM control and read-back, the two centrings and `AP_TWIN_ALPHA`. **Not allowed:** the truth, `TwinProbe`, the automatic functions; in two cases with every call recorded, none is used.

## What we did
1. **Known state:** 20 µm aperture, stigmators at zero, condenser a little weaker than the default.
2. **Three quick images of the same field, 4 µm of focus apart.** The blur changes, and the image moves if the aperture is off centre: they give focus error, astigmatism and that motion.
3. **Centre aperture and stigmators.** Off-centre, they move the image when focus or stigmator change; we measure and cancel this, as with the wobbler.
4. **Two images close to focus,** two or four more if needed.
5. **Correct, take the final image.** The exposure is in practice **fixed, with a wide margin**: for 2 and 4 nm the program never scans faster than rate 3 (`MIN_RATE` in `solver.py`), although the noise of its test images asks for less (see Limits).

This is **not new**: MAPFoSt did it on the SEM in 2013, from two images at different focus. We add alignment and settings.

**Where the fixed numbers come from** (all in `solver.py`):
- **Three were learned on practice cases with their truth:** the average spectrum of the specimen, the contrast expected for a given noise, the smallest beam (0.7 nm). The rules forbid the truth while the program runs and allow weights trained before; such constants are not mentioned, and we have not asked.
- The beam angle is read while it runs. The effect of stigmators and centrings was measured from practice images alone; condenser, pixel and exposure margin were chosen with the kit's column model or on practice cases.

## Results
The organisers' `evaluate.py`, unchanged, with `--stage-errors --fresh-twin`. All cases new, each run once, the two programs in turn on the same case. Both comparisons were fixed before they ran. All searches use our settings and our centring.

| Same cases | passed | score | time: 2 nm | 4 nm | 10 nm |
|---|---|---|---|---|---|
| **Ours**, cases 400-439 of each task | **120 of 120** | **0.959** | 3.4 s | 2.2 s | 2.1 s |
| Sharpness search, 84 focusing images | 120 of 120 | 0.875 | 8.6 s | 8.6 s | 8.6 s |
| **Ours**, cases 440-459 of each task | **60 of 60** | **0.963** | 3.0 s | 1.9 s | 1.9 s |
| **Short search**, 39 focusing images | 60 of 60 | 0.948 | 3.3 s | 3.2 s | 3.3 s |

**Focusing from a model saves about 1.0 s per case (0.3 s at 2 nm), and no failures.** The 84-image search was hardly tuned and flatters us; a search still faster than the short one may exist.

The organisers' template, with its own settings and search, passed 24 of 30 (cases 400-409), score 0.253 in 131 s. Most of our gain over it comes from settings, centring and fast scans, not from the focusing.

![The same field as found and as delivered](before_after.png)

*2 nm task, one practice case, drift off. Left: as found. Right: as delivered. Top: option A. Bottom: option B, the fast simulator.*

## Why we believe it
- **Cases kept apart.** Developed on cases 1-60. Three versions were compared on cases 240-259: all passed 60 of 60 (score 0.954 to 0.955), and by a rule written beforehand the tie went to the one that bears wrong constants best. The limit on the computer's load was relaxed after 10 of these 180 runs; the choice is the same without them.
- **Repeated** from the organisers' untouched repositories, cases 560-569: ours 30 of 30, 0.962; long search 30 of 30, 0.876.
- **Is the centring needed?** Without it 26 of 30 practice cases pass, the four failures all at 2 nm.

## Limits and open doubts
- **Nothing is shown for a real microscope.** The program inverts nearly the same beam model that makes the images. Its constants hold for this simulator, aperture, condenser and working distance. **On a real microscope the short search is the safer start:** it does not need the beam angle. A microscopist of the team says that the angle is known within about 10 % from the manufacturer's tables and that a script can set the centrings, so the fast method could be tried there too (our reading); we tested a 20 % error of the angle and all constants (14 and 26 of 30 pass), not 10 %.
- **Names:** `AP_TWIN_ALPHA` and `AP_TWIN_CONDENSER` exist only in the simulator; `AP_STIG_ALIGN_X/Y` is "not confirmed on SmartSEM" (manual). Asked about the team's real SEM, a microscopist of the team says that a script can set the centring of the aperture and of the stigmators; the names of these controls there were not checked.
- **One kind of specimen:** gold on carbon; no other was tried.
- **The time depends on the computer.** About half of our time is computing (one case measured): a slower computer reduces our lead or cancels it.
- **It may stop too early:** two wrong focus estimates that agree would not be noticed. Not seen here.
- **A simulator that is not restarted** (not the final rules): one 4 nm practice case, run just after the 2 nm cases, failed 2 of 3 times, with the aperture badly centred. Alone it passed 8 of 8.
- **Its own error estimate is far too small:** 0.002 µm, against a real focus error of 0.04 µm, mostly an offset that we have not explained (older kit).
- **Dose is wasted.** In the 120 final cases the contrast is 16 to 22 times the noise at 2 and 4 nm and 12 to 13 times at 10 nm, where 5 is enough. Electrons go with the square: 11 to 20 and 5 to 7 times those needed. Most of it could be saved at 2 and 4 nm: the program's own estimate asks for the shortest scan, about 7 times fewer electrons, and leaves 1.1 to 1.6 times the contrast asked for (practice cases 1-6 of each task). The gain in score is below 0.01. We did not change it: it is not tested under the final rules. At 10 nm the scan is already the shortest; less dose would need less beam current. On the fast simulator, which is noisier, the estimate saves only 1.9 and 3.7 times.
- **At 10 nm the beam is finer than the pixel** (1.6 against 4.8 nm): edges look jagged. The score allows it; is it acceptable in practice?

## How to run it
Linux, Python 3.12, from the repository root. No GPU, language model or separate weights. A seed takes about 15 s with the start of the simulator.

```
git clone https://github.com/christophys/MLM3_Challenges ext/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE ext/EDMORE
python -m venv .venv && . .venv/bin/activate
pip install -r challenges/c3_24_sem_resolution/requirements.txt
export EDMORE=$PWD/ext/EDMORE OMP_NUM_THREADS=1
python ext/MLM3_Challenges/sem_resolution_dose/evaluate.py --solution challenges/c3_24_sem_resolution/solution.py \
       --task S1-a --seeds 3 7 12 --stage-errors --fresh-twin
```

In place of `solution.py`: `search.py` (84 focusing images) or `search_short.py` (39). `BEAM=images` in front uses the angle measured from images (`calibrate_images.py`). `results.txt` has every run. The command was run from a clean copy on all three tasks.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges) (Koch, Kumar, Zhao; 2286959), [EDMORE](https://github.com/ben-mengz/EDMORE) (aaf8d5f), both Apache 2.0.
- MAPFoSt: Binding, Mikula, Denk 2013, [10.1017/S1431927612013852](https://doi.org/10.1017/S1431927612013852) (abstract read only).
- DeepFocus: Schubert, Saxena, Kornfeld 2024, [10.1038/s41467-024-45042-3](https://doi.org/10.1038/s41467-024-45042-3).
- Aperture alignment too: Cho et al. 2024, [10.1038/s44172-024-00230-3](https://doi.org/10.1038/s44172-024-00230-3) (abstract and introduction read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
