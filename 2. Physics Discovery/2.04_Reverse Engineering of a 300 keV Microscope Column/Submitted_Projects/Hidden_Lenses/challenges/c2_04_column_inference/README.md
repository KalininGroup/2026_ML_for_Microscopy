# 2.4 Where are the lenses of a hidden microscope column?

> **In one sentence:** on level 1, the easiest of three, 60 simulated camera images give the 18 hidden numbers of the projection system with a score of **0.994-0.996** on nine unseen columns (0.996 on six, 0.994 on three newer ones); the same fit with randomly picked settings gives **0.986** and the design drawing **0.43**. So the kind of measurement does the work and our choice of settings adds little.
>
> **This holds only if the other lenses are exactly as stated.** With the objective lens fixed, if it is 0.02 % stronger than the drawing, the fit already fails and the program hands in the drawing. A microscopist of the team says that knowing a lens to better than 0.02 % is probably unrealistic for today's TEMs, because of thermal drift and uncertain lens calibration. Freeing the objective strength as a 19th unknown keeps the mean score at **0.984-0.991 for offsets up to 1 %** in simulation (three columns, not in the published code; details below). Levels 2 and 3 are not done: there the beam deflectors are hidden too, so the known kicks the method needs are gone.

| | |
|---|---|
| Status | partly solved: level 1 only; for levels 2 and 3 the program writes the drawing as a placeholder |
| Data | simulated: the organisers' hidden 300 keV column, practice seeds |
| Checked by a microscopist of the team | knowing the strength of a lens to better than 0.02 %, as our method needs, is probably unrealistic for TEMs at present: thermal drift, uncertain lens calibration. About 1 % is a reasonable figure for how far the objective lens is from its nominal strength after calibration. Most likely only a part of our images could be recorded on a real TEM: the beam hits apertures or the alignment is lost |
| Please check first | which of our 60 settings a real TEM can record, with projector lenses off or at twice their current and large beam tilts |

## The problem
A microscope is never built exactly as drawn: lenses sit some mm off, their fields are wider or narrower, their strength is off by some per cent, and deflector coils are shifted and rotated. At level 1 the hidden part is the projection system: four lenses (position, field half-width, gain) and two image deflectors (position, gain, coil rotation). We set lens and deflector currents and record camera images. Asked: every number, its uncertainty, and whether it can be determined well, coarsely or not at all.

## What we did
1. **Measure little per image.** Specimen out; only the centre and the rms radius of the beam.
2. **Use known kicks.** At level 1 the two beam deflectors above the specimen are exactly as drawn. They move the beam by a known amount; the movement on the camera tells how the hidden lenses transfer it.
3. **Model.** The public drawing, traced with the organisers' ray tracer (which the rules allow), with the 18 numbers free.
4. **Choose the settings.** 60 out of 1173 candidates (lenses from off to twice nominal, small and large kicks), each adding the most information.
5. **Fit.** Least squares with the prior, from three starting points. If the fit does not explain the images (chi2/dof above 3), the drawing is handed in.
6. **Uncertainty** from the curvature of the fit.

## Results
Score of the kit: 0.6 x accuracy (1 - |error| / prior sigma) + 0.4 x a score of the ±2 sigma interval; 1 is perfect. The prior sigma is the building tolerance (2 mm, 15 % of the width, 5 % of the gain, ...).

| Columns of seeds 201-206 | Images | Score, mean (range) | Median error / prior sigma |
|---|---|---|---|
| Design drawing | 0 | 0.432 (0.397-0.480) | 0.60 |
| One linear step from the drawing | 60 chosen | 0.553 (0.452-0.631) | 0.31 |
| Same fit, organisers' default settings | 37 | 0.573 (0.509-0.654) | 0.39 |
| Same fit, random settings from our candidates | 60 | 0.986 (0.983-0.990) | 0.0042 |
| **Same fit, chosen settings** | 60 | **0.996 (0.995-0.997)** | 0.0013 |

![Errors per parameter and scores](result.png)

*Left: error of each parameter on the six columns, lower is better; the black bar is the uncertainty we report. Right: score.*

- **Newer columns:** the same program on seeds 501-503 (run later, for the tests of the objective lens below) gives **0.994** (0.9937-0.9941), below the 0.995-0.997 range of the table; 40 of 54 values inside 1 sigma, 54 of 54 inside 2.
- **Blind repeat** on seeds 301-303, after the last correction of the code (below): **0.996** (0.994-0.997) with chosen settings, 0.982 (0.972-0.987) with random ones, 0.408 for the drawing; with ours 54 of 54 values inside 2 sigma.
- **Chosen against random settings:** the error is about three times smaller; all 18 fits reach the same solution, while 4 of 18 with random settings stop in a wrong one (chi2 shows it).
- All 18 parameters come out "well" determined, as in the organisers' reference; the least certain are the positions along the column.
- **Intervals:** 108 of 108 true values lie inside 2 sigma and 88 inside 1 sigma; the errors are on average (rms) 0.67 of the bar, so on these six columns the bars are about 1.5 times too wide; on seeds 501-503 it is 40 of 54 inside 1 sigma, closer to the expected share.

## Why we believe it
- The program uses only public calls; true values are read after the fit, to score.
- **Two errors of ours, found and corrected:** too few rays in the model, and a beam smaller than one camera pixel whose centre we had assumed to 1.5 um (the pixel is 56 um). The second left only 11 of 18 values inside 2 sigma on a column at the edge of the tolerance, and chi2 (1.2) did not warn. Such images now count with the pixel error; no constant was tuned. Seeds 201-206 were scored before the second correction; only one fit (random settings, seed 203) has such images and it was repeated, hence the blind repeat. Details: [NOTES.md](NOTES.md).
- **Columns at the edge** (all 18 numbers at ±2.5 sigma): after the correction 18 of 18 values are inside 2 sigma (largest error 0.023 prior sigma), and 0.018 on a new column.
- **Through the organisers' server**, from a clean copy, on another unseen column (seed 207): 0.994 (drawing 0.380), 18 of 18 inside 2 sigma, 13 minutes with 4 processes. The Dec 16 rules and a further column (seed 401, 0.997) are in [NOTES.md](NOTES.md).

## Limits and open doubts
- **A "known" lens slightly wrong breaks the method.** One simulated column, objective lens stronger than the drawing:

  Off by 0.02 %: chi2/dof 45, largest error 1.9 prior sigma, rejected (drawing handed in). Off by 0.2 %: chi2/dof 789, largest error 3.7, rejected. Smaller errors were not tested. On a real microscope, after calibration, one lens still needed 0.4 % and 1.5 % more current than the model said (Pfeifer et al. 2026, table I). Tried only in simulation, not in the published code: the objective strength as a 19th unknown (33 runs on 3 columns, seeds 501-503, offsets up to +-1 %, all in [`results/objective_unknown.json`](results/objective_unknown.json)). Mean score per offset 0.984-0.991 (0.994 without offset), lowest run 0.980, none rejected; without it, every offset tested (+-0.02 % to +0.1 %, 8 runs) is rejected. The 1 % that the microscopist finds reasonable for a real objective lens is the edge of what we tested. No final claim: only three columns, the size at which it breaks was not found (+-2 % never run), and the official level 1 does not contain this offset (everything not hidden is exactly nominal).
- **Levels 2 and 3 are not covered:** the beam deflectors are hidden too, so the known kicks are gone.
- **The simulator matches the method.** Model and hidden column use the same ray tracer: the test shows that the inversion works, not that it would work on a real column.
- **Not sure: real lens fields.** Both sides use the same bell-shaped (Glaser) field, without hysteresis. *Look at:* how far measured axial fields are from this shape, and whether width and gain can be separated on a real lens, since with saturation the field shape changes with current.
- **As they are, the 60 settings are probably not usable on a real microscope** (our reading). A microscopist of the team finds it most likely that only a part of such images can be recorded, because the beam hits apertures or the alignment is lost. Which ones, and how well the fit does with the rest, we did not test. Up to 24 of the 60 images miss the camera on columns far from the drawing and are dropped (30 in one test with the objective lens 1 % off).

## How to run it
Clone [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges) and [EDMORE](https://github.com/ben-mengz/EDMORE) side by side, set `MLM3_KIT` to the first folder (or put this folder inside it), `pip install -r requirements.txt` there.
```
python run.py --seeds 201 202 203 204 205 206        # images, fit, score: about 15 min per column on 4 cores
python run.py --seeds 201 202 203 204 205 206 --design random60     # also: default37
python linear_step.py 201 202 203 204 205 206        # the one-step baseline
python figure.py                                     # result.png and the numbers of the table
python stress.py                                     # edge and "known lens" tests
python validate.py                                   # fast model against camera images
python -m mlm3.column_oracle.server --level L1 --seed 3 --budget 3000 --time-limit 5400 &    # in the kit folder
python solve.py --level L1 --seed 3 --url http://127.0.0.1:8790 --out submission.json --team ucm
```
`results/` keeps the beam measurements, so `run.py` repeats the fit without new images (delete `features_*.npz` to record again). Run again from a clean copy: `run.py` on seed 201 and on 301-303, `linear_step.py`, `solve.py` with the server, `stress.py`. Not repeated: `design.py`, which chose the settings (about 10 min).

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Kit, hidden column and ray tracer: C. Koch, M. Kumar, M. Zhao and others, [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges), [EDMORE](https://github.com/ben-mengz/EDMORE), Apache-2.0.
- T. Pfeifer, A. Lupini, E. Hoglund 2026, ray model calibrated on real microscopes ([preprint](https://arxiv.org/abs/2607.29411)): convergence angles within about 5 %, camera length up to 10 % off.
- J. Safranek 1997, LOCO ([paper](https://epaper.kek.jp/pac97/papers/pdf/4B003.PDF)), read in part.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
