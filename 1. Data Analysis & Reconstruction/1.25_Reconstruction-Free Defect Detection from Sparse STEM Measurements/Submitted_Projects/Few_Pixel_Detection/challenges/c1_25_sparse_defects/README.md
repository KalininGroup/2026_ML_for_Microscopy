# 1.25 Finding missing atoms from few pixels, without rebuilding the image

> **In one sentence:** with pixels fixed in advance, about **a third of the image** is needed to find the defects well (35 % of the pixels: F1 0.92) and **half** to find them almost as in a full scan (F1 0.95). Rebuilding the image first is not needed in our tests: on the same pixels, a network that marks the defects directly is ahead by 0.02 to 0.05 at every fraction, and ahead of FSHNet, the rebuilding network named by the challenge, by 0.06 to 0.24 (either version).

| | |
|---|---|
| Status | the question is answered on simulated images, also against the reference rebuilding network FSHNet |
| Data | 107 images of WSe2 with marked defects ([EMSeek](https://huggingface.co/datasets/gary23ai/EMSeek), Apache 2.0). **They are simulated**, made realistic by a neural network |
| Checked by a microscopist of the team | the aimed beam (the further step below): blank, move, settle and unblank can follow one another inside one jump, and 1 ms per jump is fine. Our calculation, with drift correction: the lower dose stays, no time is saved |
| Please check first | are defects missed at 25 to 35 % of the pixels acceptable for your use, or must all be found? |

![Measured pixels, direct and rebuilt detection, quality against pixels, one failure](fixed_pixels.png)
*Top: the first test image (centre, not picked) with 25 % of the pixels. Bottom right, a failure: two missing atoms that are not selenium (squares), from the test image with most of them.*

## The problem
The beam that shows the atoms can also remove selenium from WSe2 (seen at 200 kV). Measuring fewer pixels lowers the dose. The usual way then rebuilds the missing pixels and looks for defects in the rebuilt image. Is that step needed, and how few pixels are enough?

## What we did
Random pixels are fixed before the measurement, and every method gets the same ones.
1. **Direct, network:** a network marks the defects from the measured pixels alone.
2. **Direct, crystal fit:** a perfect crystal is fitted to the measured pixels; at each selenium site we ask whether one atom is missing. No training on defects beyond a few constants.
3. **Rebuilt by network:** a second network of the same size fills the missing pixels; then the crystal fit looks for defects.
4. **Rebuilt linearly:** the same with linear interpolation, the simple baseline.
5. **Rebuilt by FSHNet** ([He et al. 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/He_A_Hybrid_Frequency-Spatial_Domain_Model_for_Sparse_Image_Reconstruction_in_ICCV_2021_paper.pdf)), the reference named by the challenge, then the crystal fit. It gets the same pixels, split at random into the four sparse scans it expects; its frequency inputs are computed from these pixels as in its code. Two versions: the authors' weights as published, and the same weights trained further on our 60 development images with their loss (15,000 steps).

## Results
30 images kept apart. Precision: share of the reports that are right. Recall: share of the marked defects found. F1 joins the two (1 is perfect). Each cell: **F1** (precision / recall).

| Pixels measured | Direct, network | Direct, crystal fit | Rebuilt by network | Rebuilt linearly |
|---|---|---|---|---|
| 5 % | **0.41** (0.40 / 0.42) | 0.34 (0.32 / 0.36) | 0.36 (0.39 / 0.34) | 0.20 (0.13 / 0.42) |
| 10 % | **0.61** (0.63 / 0.59) | 0.54 (0.55 / 0.52) | 0.56 (0.63 / 0.50) | 0.37 (0.29 / 0.50) |
| 25 % | **0.86** (0.88 / 0.85) | 0.81 (0.85 / 0.77) | 0.84 (0.87 / 0.80) | 0.72 (0.73 / 0.71) |
| 35 % | **0.92** (0.95 / 0.90) | 0.86 (0.90 / 0.83) | 0.89 (0.93 / 0.86) | 0.83 (0.83 / 0.82) |
| 50 % | **0.95** (0.98 / 0.93) | 0.91 (0.92 / 0.90) | 0.93 (0.94 / 0.92) | 0.89 (0.91 / 0.88) |
| 70 % | **0.98** (0.96 / 1.00) | 0.94 (0.96 / 0.92) | 0.95 (0.96 / 0.94) | 0.93 (0.93 / 0.93) |
| 100 % | **0.98** (0.97 / 1.00) | 0.95 (0.96 / 0.94) | nothing to rebuild | nothing to rebuild |
| Position error, 5 to 100 % | 21 pm | 10 pm | 10 pm | 10 pm |
| Time per image, one processor core | 7 s | 2 to 5 s | 11 s | 5 to 13 s |

The 95 % interval of each F1 over images is at most ±0.015 (`results/same_pixels.json`, also with 2 %). The position error does not change with the fraction. The network is less exact for two reasons: it answers in whole pixels (21 pm each), and it learned the marks half a pixel off. At 50 % of the pixels, two reports in five are exact and two in five are one pixel to the right. On a graphics card each network takes 0.05 s, far less than the measurement (5 s for 25 % of the pixels at 20 µs each, without the moves between them).

**FSHNet, the reference rebuilding network**, same pixels, same detector, same 30 images (`results/fsh_tuned_test.json`, `results/fsh_asis_test.json`). F1:

| Pixels measured | FSHNet, trained on our images | FSHNet as published | Rebuilt by our network | Direct, network |
|---|---|---|---|---|
| 5 % | 0.23 | 0.17 | 0.36 | **0.41** |
| 10 % | 0.41 | 0.44 | 0.56 | **0.61** |
| 25 % | 0.73 | 0.72 | 0.84 | **0.86** |
| 50 % | 0.89 | 0.89 | 0.93 | **0.95** |

FSHNet rebuilds at half our resolution (512 pixels for our 1024), as it is built; this costs it some detail on these images. Its first trained version was broken (batch statistics of single images); it was repaired before the one run on the test images, and the broken run is not reported here.

**Is rebuilding needed?** Not in our tests, but the lead is small and has three reasons to be careful:
- The two best columns use different detectors. With the crystal fit in both, rebuilding by a network *helps* by 0.01 to 0.03 from 5 % up; linear interpolation harms.
- Part of the lead comes from defects that are not selenium, which the crystal fit cannot report. On selenium only, the lead is 0.02 to 0.04 (`results/lead.json`).
- No network was trained to find defects in rebuilt images. It could close the gap; then the answer would be "no clear difference".

**Where it fails**
- **Defects that are not selenium** (145 of 4576 marks, mostly missing tungsten). The crystal fit finds 0 of them even on the full image. The network finds 71 at 25 % of the pixels, 70 at 50 %, 141 at 70 %.
- **Below 10 % of the pixels** most reports are wrong, with every method.

## A further step: let the beam choose its pixels
This is another experiment, not the one asked: the pixels are not fixed in advance. 1 % random pixels give the lattice; then the beam visits only selenium sites, 4 pixels per visit, and leaves a site when the answer is clear.

| How the electrons are spent | All electrons | Dose on selenium | F1 |
|---|---|---|---|
| Full scan, crystal fit | 100 % | 100 % | 0.952 [0.946-0.956] |
| Fixed random pixels, crystal fit | 3.5 % | 3.5 % | 0.276 [0.268-0.284] |
| Fast scan of every pixel, crystal fit | 3.5 % | 3.5 % | 0.321 [0.311-0.329] |
| **Aimed beam** | **3.5 %** | **19 %** (14-30 %) | **0.952** [0.945-0.958] |
| Aimed, with drift correction | 3.9 % | 19 % (14-30 %) | 0.948 [0.942-0.954] |

![Quality against dose](dose.png)
*Star: the aimed beam. Left, all electrons; right, only those that reach selenium.*

**The dose claim rests on an assumed beam width.** A measured pixel also irradiates its neighbours. With a beam **100 pm wide** (full width at half maximum) selenium receives 19 % of the dose of a full scan, about **5 times less**; with 121 pm 14 % (7 times less), with 73 pm 30 % (3 times less). Against the best evenly spread method with the same F1 (45 % of the pixels) the saving at 100 pm is 2.4 times. The width changes only the dose, not F1.

**What the microscope must do** (simulated; useful = F1 above 0.90)
- **Landing:** an error of 10 pm per axis gives 0.92, 20 pm gives 0.87. Published atomic lock-on reaches 18 to 29 pm: not clearly enough.
- **Speed, our calculation:** the scan with drift correction makes about 20,800 jumps and measures about 40,700 pixels of 20 µs (0.8 s). With 1 ms per jump this is 20.8 + 0.8 = **21.6 s, against 21 s for the full scan** (1024 x 1024 pixels of 20 µs). Without the correction it is about 18 s, but then almost no drift is allowed (below). Only shorter jumps would save much time (0.1 ms: 2.9 s).
- **Blanking:** we count no electrons during the jumps. If the beam stayed on, 3.5 % would become about 12 % with jumps of 0.1 ms, and 85 to 100 % with 1 ms, about as many electrons as in the full scan.
- **All three together: one after the other, at about 1 ms per jump.** A microscopist of the team says that a scan unit can blank the beam, move it, wait until it settles and unblank it inside one jump, and that 1 ms per jump is fine. Then **the lower dose stays and the gain in time is gone**. This is an opinion, not a measured sequence.
- **Drift** ([figure](drift.png)): with 1 ms per jump the scan needs our drift correction and a quiet stage. Corrected, F1 is 0.94 at 10 pm/s and 0.92 at 15 (95 % interval 0.88-0.94); at 20 it fails. Uncorrected, it is 0.90 already at 2 pm/s and 0.62 at 5. Published stages drift below 10 to 20 pm/s, so the better ones fit; cooling holders (30 to 75 pm/s) do not. Drift and landing errors were not tested together. With 0.1 ms per jump: uncorrected useful at 10 pm/s (0.93), not at 20 (0.85); corrected up to 100.

![One image through the tool](example.png)
*The tool on the first test image.*

## Why we believe it
- Decision limits come from 20 other images. The best possible limit on the test images would raise no F1 of the table by more than 0.008.
- Positions: the crystal fit is off by 0.05 pixels on average, so there is no hidden shift. The network has one: its reports lie on average 0.45 pixels (9 pm) to the right.
- The aimed visits sent to random places fail (F1 0.28 with 4.6 % of the electrons): the gain comes from the aim.

## Limits and open doubts
1. **Simulated images.** All 107 equal the simulated images of [Khan et al. 2023](https://arxiv.org/abs/2301.07743) ([data](https://doi.org/10.5281/zenodo.7696721); correlation 0.9999, any other pair at most 0.62). The marks are exact, but noise and dirt are not real, and all images show the same lattice. Expect lower numbers on a microscope.
2. **Recorded images:** only a first look, six images without marks. The aimed beam and the crystal fit on the full image agree with F1 0.81 to 0.93 on five of them and 0.60 on one with bright dirt; one run of 18 failed completely (`results/recorded_images.txt`). This is agreement, not accuracy: a microscopist should mark a few.
3. **Rivals:** FSHNet was run, but at half resolution and with our split of the pixels into its four scans; a network trained to find defects in rebuilt images is still missing (third caution above).
4. **Voltage.** The images imitate 80 kV, where a direct knock-on of selenium is not expected; the loss in [WSe2](https://arxiv.org/abs/1805.00127) was seen at 200 kV. Dose rate may matter too, and aiming does not lower it.
5. **The 30 test images were scored before** by earlier versions of this study. No limit was chosen on them.
6. **Double vacancies:** a second colour in the data marks shadows twice as deep. In the simulated images both selenium atoms of the column seem to be missing there.

## How to run it
Python with NumPy, SciPy, Pillow, Matplotlib. On a fresh copy, in this folder:
```bash
jupyter notebook notebook.ipynb      # successes and failures; downloads two test images (2 MB), about a minute, no graphics card
python find_defects.py IMAGE.png --out my_result    # the aimed beam on one complete image, about 10 seconds
```
The tool writes a list, a dose map and a figure. It is calibrated for WSe2 at 20.6 pm per pixel and refuses other lattices; 16- and 32-bit files are rescaled. "Probable" in the list means that 9 visits gave no clear answer.

The whole study:
```bash
bash challenges/c1_25_sparse_defects/scripts/learn.sh     # from the repository root: downloads all images, trains the two networks (graphics card)
python same_pixels.py 16; python figure_fixed.py          # the table and the main figure, under 20 minutes on 16 processes
python beam_width.py 16                                   # dose against beam width
git clone https://github.com/icthrm/Sparse-Sampling-Reconstruction ../../ext/fshnet   # FSHNet (no licence stated: not copied here)
python fsh.py eval asis dev; python fsh.py eval asis test; python fsh.py train 15000; python fsh.py eval tuned dev; python fsh.py eval tuned test   # graphics card, about 25 minutes
python study.py dose 32; python study.py drift 32; python study.py slow 32; python study_net.py 32; python summary.py; python figure.py   # aimed beam, about 80 minutes
```
Run again from a clean copy: the notebook, the tool, `same_pixels.py` (with the saved networks) and `beam_width.py`; not the training. `results/study.json` counts the dose on selenium (`atoms`) with a beam of 121 pm; `results/beam_width.json` has the three widths.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Images: EMSeek, [Chen, Yuan and You](https://doi.org/10.1126/sciadv.aed0583) (abstract read); simulated by Khan et al. 2023. Challenge: Jie Fan and Hairong Qi.
- Rebuilding network: FSHNet, He et al., ICCV 2021, [code and weights](https://github.com/icthrm/Sparse-Sampling-Reconstruction) (no licence stated; read at run time, not included).
- Earlier work with a close title, defects in graphene from sparse scans: [Cao et al. 2022](https://doi.org/10.1007/978-3-030-96498-6_28) (not read).
- Aiming at one column on a microscope: [Roccapriore, Ross and Klein 2025](https://arxiv.org/abs/2506.23255). The idea is theirs; counting vacancies with early stopping is our addition.
- Sparse sampling gives no more information than a normal scan of equal dose: [Van den Broek et al. 2019](https://arxiv.org/abs/1801.02388) (abstract read).
- Drift: [arXiv 2001.11581](https://arxiv.org/abs/2001.11581). Damage: [WSe2](https://arxiv.org/abs/1805.00127), [MoSe2 at 80 kV](https://par.nsf.gov/servlets/purl/10333627), [threshold for selenium](https://arxiv.org/abs/2403.02494). Double vacancies: [Lee et al. 2020](https://arxiv.org/abs/2001.08233).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
