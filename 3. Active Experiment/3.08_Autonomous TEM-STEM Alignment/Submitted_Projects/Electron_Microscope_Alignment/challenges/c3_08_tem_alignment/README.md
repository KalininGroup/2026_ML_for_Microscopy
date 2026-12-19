# 3.8 Autonomous TEM/STEM alignment

> **Asked:** a program that aligns a simulated microscope by itself, from its images only, with few images and little time: focus and astigmatism in TEM, six aberrations of a probe corrector (C1, A1, B2, A2, C3, A3; ten numbers) from Ronchigrams. **Answer:** it does, 98.7 of 100 with the organisers' scorer on new cases. No real microscope was tried.

| Organisers' scorer, new cases | TEM focus | Corrector | Images for the corrector (150 allowed) | Mean |
|---|---|---|---|---|
| Organisers' example | 93.5 | 0 (it does not try) | 0 | 46.8 |
| Simple classical method (our code) | 93.5 (the example) | 95.5 | **144** | **94.5** |
| The same with fewer images | 93.5 (the example) | 88.2 | 80 | 90.9 |
| **Ours** | **97.4** | **100** | **16** | **98.7** |

- **The lead in score is small; the gain is accuracy with nine times fewer images:** we end at 0.02 to 0.11 of the limit, the classical method with 144 images at 1.1 to 2.4 times it.
- **TEM focus is the organisers' algorithm plus our last step.** On this simulator, a fixed shift of 1.3 nm would do as well as that step.
- **On thin carbon films that do not repeat, as in reality (simulated, with a GPU): 13 of 16** new cases end aligned within the time limit, against 7 with half the images (one look instead of two) and 5 for the classical method with 144.
- **Where it fails:** on 5 nm of carbon with noise, movement and focus spread 10 of 26 end at or outside the limit (up to 3 times it), and **neither the program nor one still image shows it**: a microscopist of the team would check by changing the focus and watching the Ronchigram, a test our program does not make. It also fails with 10 nm of carbon, very few counts, aberrations without a knob, or focus steps 5 % wrong.

![Before and after](before_after.png)
*Top left: the corrector on the organisers' simulator, flat inside the 30 mrad circle once corrected. Top right: the worst of the 16 new thin-film cases. The swirls are gone and it looks fine, but its error is 1.6 times the limit; a perfectly aligned film shows the same grey clouds. Bottom: TEM focus. The images look like the same noise before and after; their Fourier transforms show the alignment: oval rings become one wide, round ring. Corrector and TEM example: the first of our new cases (501), not picked.*

| | |
|---|---|
| Status | Solved on the organisers' simulator; works on thin simulated carbon with a GPU. Not submitted |
| Data | Simulated: TEM-view (score), abTEM potentials (second simulator, independent scattering), our own (training) |
| Please check first | The aberrations that TEM-view leaves out. A microscopist of the team says from experience that after a normal tuning they stay below the sizes where our method should still work at 30 mrad; our one test with all of them at those sizes together failed (0 of 10), so this is the point to measure on a real corrector |

## What we did
**Corrector.** The signal is the *Ronchigram*, the shadow image of a thin film in the focused beam.
1. Record 16 Ronchigrams at known focus steps.
2. A neural network, trained only on our own simulator, gives a rough estimate.
3. A physics fit finds the film, the six aberrations and the specimen's movement that explain all the images, from small to large angles.
4. If the images are not explained (weak films; needs a GPU), the movement is measured first on the middle images, and the fit is repeated with a spread of focus and from other starting points.
5. **Second look** (weak films only): the knobs are set, 16 new Ronchigrams are recorded 25 to 100 nm from the new focus, and the fit starts again from zero. Then the knobs are set a second time.

**Why a second look?** At 350 nm from focus the beam lights 31 nm of film, but our model has a film of 9.9 nm that repeats. A real film does not repeat, so the first answer is slightly wrong, mostly in coma. Within 100 nm of focus, with small aberrations, the beam lights less than 9 nm, and the model fits.

**Which aberration first?** The one that small angles show. The phase error of focus and twofold astigmatism grows with the square of the angle, of coma and threefold astigmatism with the cube, of spherical aberration and fourfold astigmatism with the fourth power. At 10 mrad the largest hidden astigmatism is 19 times the limit, coma 8, focus 6, threefold 2.7, spherical 0.5, fourfold 0.1. So the fit starts inside 10 mrad and opens to 45 mrad in six steps. The ten knobs are set together.

**TEM focus.** The organisers' example stops 1.2-1.3 nm from the target, because its fit leaves out the amplitude contrast. We then take three images 120 to 200 nm further from focus, where there are more rings, and fit them with it. They are taken on the side of focus where the knob (±150 nm) has room.

## Result 1: the organisers' score
Official scorer with its time limits, 2 processor cores, no GPU. Cases 501-540 for TEM focus, 501-510 for the corrector; no version had seen them. The table is at the top.

- **What 100 means.** Corrector: phase error at most pi/4 everywhere inside 30 mrad (our "limit"), then a smooth fall: still 96 at 1.6 times that, and the kit calls 75 or more aligned (classical method: 10 of 10 cases with 144 images, 8 of 10 with 80). TEM focus: 100 x (1 - error / 4), with the error in units of pi/4, so every TEM case, the example's too, is already aligned; our last step takes the focus error from 1.3 nm to 0.0-0.8 nm.
- **The classical method** (`classical_rival.py`) needs no training and no model of the film. It reads the aberrations from the shape of the detail in small patches of the Ronchigram, corrects, and repeats, 16 images per round. The idea is published (Sawada 2008, Akima and Yoshida 2014); the code is ours, and a better tuned one could score higher.
- **The last TEM step** has no room under focus in 19 of the 40 cases. Taken on the other side of focus it lifts them from 93.7 to 98.9; the other 21 do not change (96.0). The rule was fixed on other cases. It takes TEM focus to 10 to 15 of the 60 images allowed and adds under a second.
- **What the score does not show.** TEM-view has one noise-free film with the optics of our fit, and one specimen for TEM focus. Steps 4 and 5 do not act here.
- **Checked again** with these files in a clean copy, on other new cases (8801-8812 TEM focus, 8801-8805 corrector; two of the five on a GPU): ours 97.6 and 100, no case stopped with an error; the classical method 96.6 with 144 images (0.99 to 2.24 times the limit) and 91.4 with 80.

**Time limit, 300 s:** 67 to 75 s per corrector case here, 72 to 103 s in a last check from a fresh copy (8 new cases, seeds 6417-6424, no graphics card: mean score 99.2); 146 to 269 s in an earlier run on a busy machine. The program stops by the clock at 270 s and sets every better answer at once. With about a quarter of the computing power still 100 in 9 of 9 cases (earlier version); stopped from outside at 120 s, 60 to 88.

## Result 2: films that do not repeat
The beam is followed through [abTEM](https://github.com/abTEM/abTEM)'s carbon potentials by our own program (within 0.1 % of abTEM's contrast on the images compared). Two films: 3 nm without defects, and 5 nm with 3000 counts per pixel, movement of 0.3 Å per image and focus spread of 3 nm together. Aligned = phase error at most pi/4 inside 30 mrad; the start is 105 to 454 times that.

| Aligned (3 nm + 5 nm) | Images | First set, 22: card 1 / card 2 | Second set, 16: card 2 | **Third set, 16, time limit on**: card 1 |
|---|---|---|---|---|
| One look | 16 | 8 / 10 | 5 (4 + 1) | **7** (6 + 1) |
| **Two looks (delivered)** | 16 + 16 | 18 / 17 | 13 (8 + 5) | **13** (8 + 5) |
| One look, 32 different focus steps | 32 | not run / 18 | 9 (7 + 2) | not run |
| One look, the 32 focus steps of "two looks" | 32 | not run / 10 | not run | not run |
| Classical method, 5 / 9 rounds | 80 / 144 | not run | 0 / not run | 2 (2 + 0) / 5 (5 + 0) |

**Time limit.** The first two sets were run without a time limit, on shared cards, where many double looks took longer than 300 s. The third set uses the program's own limit of 270 s, alone on a desktop GPU (RTX 5080): 191 to 222 s per case, libraries included. The program keeps 45 s of it for the second look, so that a slower card shortens the first.

Two looks against one of 16, exact paired test: p = 0.002 (first set, card 1), 0.07 (card 2), 0.008 (second set), 0.03 (third set). The two-look version was fixed before all three sets. The third set was new for every version. The second was new for the two-look version only: it had first been used to test one look with 32 images.

- **Two looks against 32 different steps in one look:** a tie in the first set (17 and 18), which by the rule we had fixed means "more images help", not "a second look helps". In the second set 4 gained and 0 lost (p = 0.13): not proven either.
- **The correction in between matters:** the same 32 focus steps, all before the correction, align 10 of 22 (p = 0.04 against two looks).
- **Near misses give no warning.** In the first two sets seven double looks ended outside the limit (1.02 to 3.0 times it), all on the 5 nm film. They leave 21-25 % of the contrast unexplained, good answers 17-22 %. What is left is mostly coma. The third set adds three on the same film (1.00, 1.32 and 1.59), again without a warning.
- **Results near the limit depend on the computer.** The same program on the same type of graphics card repeats exactly; another type changed 4 of 22 single looks and 7 of 22 double looks, with totals of 8 and 10, 18 and 17.

## Result 3: films that repeat, one look only
Nine misalignments in five conditions on abTEM images, 3 nm of carbon: 36 of 45 series aligned (69-89 %), against 21 before step 4 (33-60 %). In four conditions the film repeats every 9.9 nm as our fit assumes, which helps us. On the film that does not repeat it was 4 of 9, the reason for step 5. Details: `results/summary_of_counts.txt`.

**Where it fails** (one look; step 5 not tried; `results/harder_conditions.txt`): 300 counts per pixel 3 of 10; 10 nm of carbon 0 of 4; aberrations without a knob 0 of 10 (older version; a hard test: in nine of the ten the extra aberrations alone are 1.1 to 2.05 times the limit, and our own error on the ten knobs was above it too, 1.6 to 13.7).

## Limits and open doubts
- **Focus steps must be exact to about 2 %** (3 nm film, few old cases, exploratory). Steps 2 % too large already break one look (0 of 4, errors 5-8; with 32 images 0 of 6); two looks align 4 of 4. At 5 %: one look 0 of 7, two looks 2 of 7. At 22 %: no rescue (44 and 56). Lorenzen et al. measured 1.22 ± 0.02 on one FEI Titan Themis at 300 kV. **Calibrate the focus steps first.**
- **Drift of the optics.** Focus and astigmatism of a real corrector drift by about 1 nm per minute (Kimoto and Ishizuka 2017); our limit is 0.70 nm of focus. After minutes of calculation the first answer is out of date. In three trials with this drift (2 s per image, 4 minutes of calculation, our assumption) two looks lowered the error from 12-13 to 1.3-2.4: better, not aligned. A quick last focus is still needed.
- **Dose.** Near focus the beam is small: at 100 pA and 0.1 s about 10,000 electrons per Å² per image at 100 nm and 160,000 at 25 nm, and the whole second look falls on one spot. Damage and contamination of the film are not simulated.
- **Aberrations without a knob.** Opinion of a colleague in the team, not a measurement: it should work only with star aberration below about 1 µm and C5 below 1-2 mm at 30 mrad, or with a target of 20-25 mrad. We never varied these one at a time, nor the target angle. Our one test is less hopeful: star (1 µm), fourth order (10 µm) and C5 (1 mm, all standard deviations) together gave 0 of 10. Asked how large these are on a real corrector after a normal tuning, the same microscopist answers, from experience, that they stay below the values above, so the method should work at 30 mrad on a tuned corrector; experience, not a measured table, and the tension with our 0 of 10 stays open. By calculation, at 200 kV, 1 µm of star takes 0.65 of our limit at 30 mrad and 0.31 at 25; 2 mm of C5 0.78 and 0.26.
- **Still shared by test and fit:** angle scale, aperture, the six aberrations, ideal knobs that do not shift the image, a coherent point source, a perfect detector. Pattison et al. report that changing A3 moved the field of view too far. Source size and detector blur wash out the fine detail that the fit needs: not tested.
- **Where is zero focus in a thick film?** We count it from the middle. Counted from the entrance surface, 1.5 to 2.5 nm away, most cases would be outside the limit.

## How to run it
Needs Python with numpy, scipy and torch (`pip install numpy scipy torch`), and Node.js 20 or later. From the repository root:
```
mkdir -p ext && cd ext
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026
git clone https://github.com/Advanced-EM/TEM-view
git -C TEM-view checkout $(cat TEM-view-hackathon-2026/TEMVIEW_COMMIT)
cd TEM-view-hackathon-2026/challenges/02-auto-alignment
python evaluate.py ../../../../challenges/c3_08_tem_alignment/submission.py --seeds 1-2
```
Cases of Result 1: `--seeds 501-540 --task tem-focus-stig` and `--seeds 501-510 --task corrector-ronch`; the classical method: `classical_rival.py` in place of `submission.py`, with `ROUNDS=9` in the environment for 9 rounds. Saved results: `results/new_cases/` (`check_*`: the second run). Up to 5 minutes per corrector case. The program needs `submission`, `drift_solver`, `solver`, `fast_sim`, `ronch_sim`, `model`, `ctf`, `tem_focus` and the weights `coarse8.pt`.
- Result 2, in this folder, with a GPU: `python make_potentials.py pot 30 143` (abTEM 1.1), `python single_round_test.py two A 143`; film B: folder `potB`, thickness 50. Other variants: top of the file. With the time limit: `python second_round_test.py --limit A 143`; the classical method: `python rival_thin_film.py A 143`; saved in `results/time_limit.txt` and `results/rival_thin_film.txt`. Table from our saved runs: `python count_thin_film.py`.
- Result 3: top of `count_new_cases.py`. Training, not repeated: `train.py --coarse --carbon --init OLD.pt`; `run_robust.sh` trains OLD.pt.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- TEM-view, kit and example algorithm: R. dos Reis, Northwestern University. **`tem_focus.py` is his example, unchanged**: Copyright © 2026 Roberto dos Reis, used under the [kit's licence](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/main/LICENSE.md) (attribution, no commercial use), not under our MIT licence. abTEM: [Madsen and Susi 2021](https://doi.org/10.12688/openreseurope.13015.1).
- Aberrations from pieces of the Ronchigram, the idea of the classical method: [Sawada et al. 2008](https://doi.org/10.1016/j.ultramic.2008.04.095) (autocorrelation, up to fifth order, on a real 300 kV microscope) and [Akima and Yoshida 2014](https://doi.org/10.1093/jmicro/dfu010) (series of focus steps; large defocus, astigmatism and coma). Only the abstracts of these two were read.
- Aberrations from one Ronchigram by a network: [Bertoni et al. 2023](https://doi.org/10.1016/j.ultramic.2022.113663). Tuning a real corrector: [Pattison et al. 2024](https://arxiv.org/abs/2410.14873), section 3.3. Stability: [Kimoto and Ishizuka 2017](https://doi.org/10.1016/j.ultramic.2017.03.021). Focus steps: [Lorenzen et al. 2025](https://doi.org/10.1063/5.0238580).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
