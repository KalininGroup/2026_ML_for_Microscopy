# 1.9 Reading defocus, astigmatism and crystal from one TEM image

> **In one sentence:** can a program read the settings of the microscope from one image, and the crystal from one diffraction pattern? On new simulated cases with known answers we score 99.1 of 100 for defocus and astigmatism
> (TEM-view's own routine: 84.4) and 90.7 to 95.4 for the crystal. **For gold at a camera length of 1500-2000 mm our lattice parameter is not reliable** (within 0.02 Å in 10 of 32 test images; the crystal is right in 27).

| | |
|---|---|
| Status | both parts solved on our own test cases; second version of part A (see "A second look"); nothing was submitted |
| Answer file | [`submission/predictions.csv`](submission/predictions.csv): our answers for the challenge's 92 cases (60 CTF, 32 diffraction), in the kit's format |
| Data | simulated, with the organisers' program TEM-view |
| Not reliable | the lattice parameter of gold at 1500-2000 mm, three of our 32 answers (diff-009, 015, 016). A microscopist of our team would not accept it either: such camera lengths are for angular resolution, and many measurements must be averaged |

## The problem
**Part A.** Defocus and two-fold astigmatism decide whether an atom looks dark or bright. They leave dark rings in the power spectrum of the image, the zeros of the *contrast transfer function*. Astigmatism turns the circles into ellipses.
**Part B.** A diffraction pattern with a known scale must be recognised as gold, silicon or SrTiO3, with its lattice parameter.

## What we did
No training.
1. **Rings** (`ctf.py`). We fit the whole power spectrum at once with the known formula for the rings, times a smooth envelope, plus a smooth background, up to 0.54 1/Å. Of several starting points, the solution with the highest likelihood is kept.
2. A small constant phase (-0.1 rad, standing for amplitude contrast) removes most of a defocus bias of 1 nm. It was set on 40 development cases.
3. **Spots** (`diffraction.py`). Each spot is measured together with the one opposite to it, so the centre does not matter.
4. For each of the three crystals, the lattice parameter is fitted to the spots; the crystal whose allowed reflections place the spots best wins. The search is limited to +-4 % of the handbook value.

## Results
Score of the organisers, 0 to 100 (**higher is better**), falling with the error over 5 nm (defocus), 3 nm (astigmatism), 10 degrees (axis); in part B half is for the crystal, half for being within 0.02 Å.

| Part A, new cases | Cases | Ours, second version | Ours, first version | TEM-view's routine |
|---|---|---|---|---|
| Astigmatism 0 to 40 nm, as in the challenge | 120 | **99.1** | 95.5 | 84.4 |
| Astigmatism 0 to 6 nm, the difficult ones | 60 | **93.8** | 50.3 | 80.9 |

On the 120 cases the gain over the routine is 15 points (95 % interval 11 to 19). Median defocus error over the 180: ours -0.14 nm, the routine's -1.10 nm.

| Part B | Patterns | Right crystal | Within 0.02 Å | Score |
|---|---|---|---|---|
| Simulator's default thickness, no tilt | 60 images of 15 patterns | 100 % | 93 % | **95.4** |
| Random thickness 8-30 nm, tilt up to 2 degrees | 180 images of 45 patterns | 97 % | 88 % | **90.7** |
| Simple rival: our crystal name with its handbook lattice parameter | the same two sets | 100 and 97 % | the same | **100 and 97.2** |

**The simple rival scores higher than our measurement,** because the simulator uses exactly the handbook values. It measures nothing: a strained or unknown crystal would get the handbook number too. The organisers give no reference method for part B.

Each pattern is counted at four doses; the dose hardly matters, the number of spots on the camera does.

**Where does it fail?** (`where_it_fails.py`.) Part A, the 120 cases, by electrons per pixel and by defocus:

| Score | 50 | 200 | 1000 | no noise | -150 to -100 nm | -100 to -50 nm | -50 to -20 nm (near focus) |
|---|---|---|---|---|---|---|---|
| Cases | 30 | 30 | 30 | 30 | 44 | 52 | 24 |
| Ours | 99.2 | 98.9 | 99.1 | 99.4 | 99.1 | 99.3 | 98.8 |
| TEM-view's routine | 88.3 | 80.9 | 82.9 | 85.4 | 90.0 | 86.9 | 68.7 |

In these ranges neither dose nor focus makes ours fail; very small astigmatism does (second line of the table above). Part B, default / random thickness; the 32 images of gold at 1500-2000 mm are only 8 patterns, each at four doses:

| | Images | Right crystal | Also within 0.02 Å |
|---|---|---|---|
| Gold, 600-1000 mm | 12 / 36 | 12 / 36 | 12 / 36 |
| **Gold, 1500-2000 mm** | 8 / 24 | 8 / 19 | **4 / 6** |
| Silicon and SrTiO3, 600-1000 mm | 24 / 72 | 24 / 72 | 24 / 69 |
| Silicon and SrTiO3, 1500-2000 mm | 16 / 48 | 16 / 48 | 16 / 48 |

![Results](figure.png)
*A: power spectrum of one image; the orange curves are the dark rings we predict (right half only). B: our defocus error stays near zero, also with almost no astigmatism; the routine has a constant bias and eight large failures.
C: lattice parameter, grey = within 0.02 Å; gold fails at 1500-2000 mm.*

## A second look at the test images
A check of our first answers rendered the challenge's images again with the simulator, which always draws the same film, and found 5 of 60 answers badly wrong, all with small astigmatism. This is a second look at the test set and we declare it. We knew which images were suspect before we wrote the new fit, but neither they nor the values of that check entered the choice of settings: we corrected the cause.
- **Known before.** Our first page already reported this fault on our own cases (four of 80, all below 3 nm of astigmatism). The check showed that it also hit the challenge, and pushed us to make more practice cases of that kind.
- **Cause.** Before the fit, the spectrum was divided by its running mean over a few rings. When the rings are nearly circles this erases the rings themselves, and the fit invented an astigmatism. The fit also stopped at 0.40 1/Å, where an image near focus has no dark ring yet.
- **Correction.** Only the slow fall of the spectrum is divided out, the fit goes to 0.54 1/Å, and one likelihood is used from start to end. Settings were chosen on 160 practice cases, half of them drawn with at most 6 nm of astigmatism, then frozen, tested on the 180 new cases above, and run once on the challenge.
- **Effect.** All 60 values moved, 50 very little. Against the values of that check, part A goes from 88.2 to 98.8. Part B did not change.
- **The gain without that emphasis.** On the 120 new cases drawn evenly from 0 to 40 nm, as the organisers describe theirs, it is 3.6 points (95 % interval 1.8 to 6.1).

## What we expect on the challenge
About **97 of 100** (mean of the two parts): 99 for part A and 95 for part B. The two parts rest on different grounds:
- Part A: our cases use the same program, the same film and the stated ranges. The check above, which matches the challenge's own images, gives 98.8.
- Part B: 95.4 if the patterns have the simulator's default thickness and no tilt, as their total intensity suggests; nearer 91 if not. The same check gives 96.0: all 32 crystals agree, and the lattice parameter of gold is outside the tolerance in two patterns at 2000 mm.

These are forecasts for this simulator only. The organisers hold the true answers.

## Why we believe it
- The 180 new cases were made after the method was frozen and scored once, with the organisers' code. Part B too was frozen before its 240 tests.
- On another area of the film (40 cases, stage moved by 29 nm) the score stays at 98.1, against 93.4 for the first version and 76.6 for the routine: the settings are not tied to one film.
- Our cases follow the conditions stated by the organisers but come from the same simulator. This says nothing yet about real images.

## Limits and open doubts
1. **Very small astigmatism.** Below 1 nm the amount is right within 1 nm, but the axis is off by 10 degrees in half of the cases. Does this matter in practice?
2. **Gold at long camera length: lattice parameter not reliable.** The score falls to 71 at 1500 mm and 33 at 2000 mm with tilt, and 5 of 12 images at 2000 mm are called silicon. In the challenge, diff-015 and diff-016 (2000 mm) show four spots. They disagree: one pair gives 4.10-4.11 Å, the other 4.05 (handbook 4.078), and our fit keeps only one pair. There one pixel of the camera is worth 0.033 Å, but spot centres are measured to a fraction of a pixel: the cause is rather the few spots and a fit that keeps one pair.
   We leave both answers as measured; writing the handbook value instead would be copying. The microscopist's "no" is about the camera length, so it also concerns silicon and SrTiO3. In the simulator these stay right at 1500-2000 mm, but there the scale is exact, which a real camera length is not.
3. **Same film every time.** TEM-view always draws the same carbon film. Its grain could be learned and divided out; we do not: it would not help on a real microscope.
4. **A shortcut we noticed:** several noise-free challenge patterns have exactly the total intensity of the simulator's default specimens. We did not use it: it would recognise the file, not measure the crystal.
5. We did not compare with CTFFIND5, the usual program in cryo-microscopy.

## How to run it
Clone the [kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026) and [TEM-view](https://github.com/Advanced-EM/TEM-view) (commit in the kit's `TEMVIEW_COMMIT`; needs Node.js) into `ext/`, and create `outputs/1.09/fresh_all/` and `fresh_small/`. Python with NumPy, SciPy, Matplotlib:
```bash
python predict.py  # 92 answers -> outputs/1.09/predictions.csv
python make_dev.py 120 202 ../../outputs/1.09/fresh_all  # new CTF cases with known answers (202 = seed)
python make_dev.py 60 201 ../../outputs/1.09/fresh_small 6    # the same, astigmatism up to 6 nm
python dev_ctf.py ../../outputs/1.09/fresh_all  # score of part A; then the same with fresh_small
python test_diffraction.py 1  # part B, 240 images (1 = seed)
python figure.py  # figure.png, from the saved fits
python where_it_fails.py  # the two tables by dose, focus and camera length, from the saved results
```
All run again from a clean copy for this page: the answer file comes out identical to the last digit, and so do the scores. A few minutes in all on 3 cores.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Simulator, cases and scoring: Roberto dos Reis (Northwestern University); the kit's licence allows use within the hackathon with attribution.
- Fitting rings in the same way: CTFFIND5, [Elferich et al. 2024](https://doi.org/10.7554/eLife.97227) (partly read). It subtracts a smooth background and starts from circular rings, then refines with astigmatism; we divide out a smooth fall and try circular and elliptical rings from the start.
- Matching patterns to a library: py4DSTEM, [Ophus et al. 2022](https://doi.org/10.1017/S1431927622000101) (partly read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
