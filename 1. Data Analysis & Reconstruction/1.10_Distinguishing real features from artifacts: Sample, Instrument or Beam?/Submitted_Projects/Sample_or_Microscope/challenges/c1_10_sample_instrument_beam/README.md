# 1.10 Did the sample change, or was it the microscope, or the beam?

> **In one sentence:** five TEM frames of the same place differ: who is responsible? Simple physical rules answer right in 449 of 480 new simulated series (official score 91.4 of 100; the organisers' rules: 55.0).
> They fail on small focus or astigmatism steps in graphene, and on a drift that starts late: in protein they find 0 of 32.

| | |
|---|---|
| Status | solved on our own simulated series; the rules were changed once after a look at the test series (see "A second look"); nothing was submitted |
| Answer file | [`submission/predictions.csv`](submission/predictions.csv): sample, instrument or beam for all 90 series of the challenge, in the kit's format; the 60 unlabelled ones are scored |
| Data | simulated only: 90 series of the challenge (30 labelled) and 960 made by us, all with the organisers' program TEM-view |
| Checked by a microscopist of the team | SrTiO3 series 029, last row of the figure (the lattice gets 2.5 times stronger after the third frame): after our check of the focus, the microscopist agrees with our reading, a drift of the holder that settles. The answer stays "sample", as the kit counts it; on a real microscope it is an effect of the instrument. Details under "Series 029" |

## The problem
Mistaking drift or damage for a property of the material means publishing an artefact. Each series has 5 frames, 2 seconds apart, and the stage position written by the microscope. The answer is one of three:
- **sample**: nothing happened, everything just follows the stage;
- **instrument**: a step in focus or astigmatism, a drift that the stage log does not show, or a defect of the detector;
- **beam**: the specimen is being damaged.

## What we did
No training: rules that can be read. The main tool is the *agreement* between two frames. Every image is a sum of waves. If the object has not changed, they keep their place (phase) under noise and a mild, even blur; a change of focus or astigmatism flips the sign of whole rings of waves, and that is what we detect. We align two frames with the stage log, correct for counting noise, and get 1 for an unchanged object, less if it changed.

| What we see | Answer |
|---|---|
| the agreement stays near 1 | sample |
| bright pixels or a column stay on the detector while the specimen moves | instrument (detector) |
| the agreement comes back after a shift that the stage log does not know, in most pairs of frames | instrument (drift) |
| it is lost once, with steady frames before and after | instrument (focus or astigmatism step) |
| the strength of the waves, or of the lattice peaks, changes once in a way that motion blur cannot explain | instrument (a smaller step) |
| it is lost a little at every frame; in protein, the coarse detail (above 7 Å) loses more than 1.85 % | beam |

"Beam" is allowed only for the most beam-sensitive specimens (a prior taken from the kit's simulator, not physics; SrTiO3 and silicon can also be damaged on a real microscope): protein, MOF, and graphene above about 86 kV.

## Results
Official score, 0 to 100 (**higher is better**): the mean of two F1 averages, one over all series and one over graphene and protein only, the two specimens that occur with all three answers.

| New series, made after the rules were fixed | First 240 | Second 240 | All 480 | Wrong of 480 |
|---|---|---|---|---|
| **Ours, second version** | 92.0 | 90.8 | **91.4** | 31 |
| Ours, first version | 83.8 | 80.6 | 82.2 | 60 |
| Organisers' rules | 58.2 | 51.9 | 55.0 | 178 |

The gain over the first version is 8 points in the first set (95 % interval 3 to 13) and 10 in the second (4 to 16). Without the rule on materials the first set gives 82.0. The 30 labelled series are all right, but the rules were tuned on them.

![Results](figure.png)
*A: what the program receives. Rows 1 to 3 are labelled series, all answered right, **picked by us as clear examples**: in many series, above all in protein, the eye sees much less. Row 4 is the series we doubt most. Each frame is divided by its mean and lightly smoothed; the five frames of a row share one grey scale, so the jump in row 4 is real.
B and C: the first 240 new series. B: protein; crosses are wrong answers. C: right answers by specimen and true origin.*

**The 31 errors:** 16 in graphene (8 small steps or drifts not seen, 5 damaged series, 3 undisturbed), 7 in protein, 7 undisturbed crystals (6 silicon, 1 gold) called instrument, 1 step not seen in SrTiO3.

## What we expect on the challenge
**About 91, and with only 60 series anything from 82 to 99** (95 % of draws from our 480 series with the challenge's mix of specimens). This holds as far as our series are like theirs. SrTiO3 is not: there neighbouring frames lose twice as much agreement in the challenge (median 0.21 against 0.10), so our forecast is least safe. MOF differs too, but is always "beam".

## A second look at the test series
A check of our first answers, made on the unlabelled frames, named five that looked wrong: 023, 029, 049, 081 and 089. We knew these names **before** we wrote the present rules, so this is a second look at the test set and we declare it. No answer was changed by hand.
- **What was wrong.** A change of contrast was ignored whenever the blur changed at the same frame, which happens in every protein series. And our practice series had the wrong defocus for protein and almost no effect of dose.
- **Correction.** Limits were chosen on 480 new practice series (the first 240 had half the right dose) and on the labelled ones, frozen, tested once on the first 240 above, and run once on the challenge. Five answers changed: 023, 081 (now beam), 049, 089 (now instrument), and 065, which the check had not named.
- **How much hangs on the hint?** The four named answers that changed are all protein. If protein keeps its old rules, the gain on the 480 series is 4 points instead of 9. The four do not sit at a limit: 049 and 089 exceed twice a limit that did not change, and 023 and 081 (2.8 and 3.3 %) stay "beam" with any limit between the labelled undamaged and damaged series (1.76 and 2.19 %).

## Series 029: a declared doubt
The contrast of SrTiO3 series 029 jumps after frame 3 (0.15, 0.15, 0.15, 0.38, 0.38). We answer "sample" (a holder drift that settles, tested in `settling.py`), but a focus change, i.e. "instrument", is possible and not excluded; the true answer is not public.

## Why we believe it
Both sets of 240 were judged with fixed rules; the second was made later by a reviewer, from another seed. Our protein fades at about the same rate per dose as the labelled series.

## Limits and open doubts
1. **A drift that starts late is missed in protein.** In all our new series a drift runs from the first frame, so the score above does not cover this case. In the 80 undisturbed series of the first set we changed only the stage log, as if the specimen moved 0.24 nm per frame unseen (`late_drift.py`). Answered "instrument", of 16 each:

   | Drift starts | protein | graphene | gold | silicon | SrTiO3 |
   |---|---|---|---|---|---|
   | at frame 4 | **0** (all "beam") | 7 | 16 | 16 | 13 |
   | at frame 5 | **0** (15 "sample", 1 "beam") | 6 | 13 | 15 | 13 |

   The rule wants to see the shift in most pairs of frames, and a late drift cannot give that. We did not change it: the limits are frozen.
2. **Our limit for protein (1.85 %) holds only for these doses.** Practice and labelled series have the same empty gap: undamaged up to 0.9, damaged from 1.5 electrons per Å² per second. Between the two the limit would mean little. Our damaged series also reach 3.5, more than the labelled 2.7; without those above 2.8 the first set gives 91.7.
   "Undamaged" is the simulator's word: 0.9 for 8 seconds is about 7 electrons per Å². For a real protein [Grant and Grigorieff 2015](https://doi.org/10.7554/eLife.06980) find the best exposure for detail of 3 Å at about 11 (at 300 kV), where the signal has long begun to fade, and for 8 Å at about 27. At what dose would you call protein damaged?
3. **The sizes of steps, drifts and defects are our choice.** The organisers' are not published.
4. **Graphene near focus** may show no lattice. Then we answer "sample" unless we see damage.
5. **The 86 kV limit.** [Meyer et al. 2012](https://arxiv.org/abs/1203.2372) find that knock-on damage of graphene sets in smoothly between 80 and 100 kV. Our exact number is a guess, but here it decides nothing: all graphene series are at 80 or 200 kV.
6. **Not a real microscope.** Defects are added by hand; charging and contamination are absent. No real series was tried.

## How to run it
Clone the [kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026) and [TEM-view](https://github.com/Advanced-EM/TEM-view) (commit in `TEMVIEW_COMMIT`; needs Node.js) into `ext/`, and create `outputs/1.10/`. Python with NumPy, SciPy, Matplotlib:
```bash
python run.py fresh write           # score on the labelled series; 90 answers -> outputs/1.10/predictions.csv
python make_cases.py 240 22         # the first 240 new series (22 = seed; 33: the second; 11 and 21: practice), 5 to 20 minutes
python test_made.py kit22 > ../../outputs/1.10/test_kit22.txt    # a few minutes
python figure.py ../../outputs/1.10/test_kit22.txt
python settling.py                  # the test on series 029, seconds
python late_drift.py                # drift that starts late, about 2 minutes
```
Run again from a clean copy: the 90 answers come out identical. The simulator's noise is not fully seeded, so series made again differ a little (91.9 instead of 92.0). The scripts for the organisers' rules and our first version are not in this folder. `dev*.py`, `explore.py`: early exploration.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Series, simulator and scoring: Roberto dos Reis (Northwestern University); the kit's licence allows use within the hackathon with attribution.
- Agreement between frames in Fourier space, followed with dose: Grant and Grigorieff 2015, cited above (partly read). Graphene: Meyer et al. 2012, cited above (partly read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
