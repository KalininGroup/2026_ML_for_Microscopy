# 1.15 joint contact point: longer notes

Start with the [README](README.md). nm figures are "median / 90 % of the curves below"; a period has 612 samples.

## The rule, fixed before the test
(1) First touch on contact laws that no method was trained on, all curves. (2) The same on each method's surest 80 %, so that nobody wins by refusing. (3) Refusals. (4) The minimum of the dip. On real maps the height test decides. The joint network, its limit for a refusal and the settings of the rivals were frozen; each test ran once. What was added or corrected after the test is marked "after the test".

## Simulation, the rest of the numbers
**Two published methods**, tuned on separate curves of the same simulator (an advantage for them):

| | Slow lever | 10 kHz | 18 kHz | Tester's curves |
|---|---|---|---|---|
| Ratio of variances (Gavara 2016) | 2.46 / 20 | 1.24 / 4.8 | 1.14 / 7.0 | 0.91 / 17 |
| Lever model after Morozov 2026, our program of it | 2.77 / 17 | 1.20 / 7.7 | 1.01 / 6.9 | 2.14 / 37 |

The lever model has no solution for 58-72 % of the curves, and at 10 kHz its tuned settings practically switch it off. This says little about Morozov's own method.

- **Surest 80 %:** joint 0.53 / 1.9, 0.27 / 1.1, 0.13 / 0.6 (slow, 10, 18 kHz); colleague's network 1.17 / 3.1, 0.52 / 1.6, 0.29 / 0.9.
- **Minimum of the dip:** joint 0.45 / 1.5, 0.18 / 0.5, 0.09 / 0.3; colleague's 1.28 / 3.1, 0.29 / 0.9, 0.15 / 0.4. In the tester's set 0.24 / 0.8 against 0.36 / 2.3; on stiff 10 kHz curves the colleague's is better (0.09 against 0.16 nm).
- **Without soft layers, relaxation, drag and two of the colleague's laws in the training:** 0.60, 0.29, 0.14 nm, no worse. So the result does not rest on having trained on something close to the thin film of the test.
- **Without any curve of the colleague in the training:** 0.65, 0.34, 0.16 nm, but more refusals (9-40 %).
- **Where the joint network is weak in the tester's curves:** a lever that rings more slowly than in the training (4.5 nm, 85 % refused), very soft samples (5.4 nm, 60 % refused, 14 % of the kept curves wrong by more than 5 samples), soft curves without attraction (0.54 / 4.5 nm, level with the older fit).
- **Is the minimum plus a constant enough?** With the best fixed shift for each lever and material it finds first touch on the tester's soft curves within 10.9, 1.45 and 1.66 nm (median; slow, 10, 18 kHz), the joint network within 0.41, 0.22 and 0.17. So no, not for first touch. (After the test.)

**The older networks of the colleague** (his first version, replaced by him the same day) are still in `results/` as "colleague, older". They are not a result of his present method.

**Modulus.** Error caused by the contact point alone, on simulated soft curves, for a sphere and the right contact model: joint 11, 7.5 and 6.6 % in our test (slow, 10, 18 kHz), colleague's 14, 10.5 and 8.5, older fit 26, 15 and 16. In the tester's set 2, 7 and 14 %. The difference comes mostly from the contact laws: on the sticky JKR contact and the liquid bridge of our test the joint network answers early. On the slow lever the tester also presses about four times deeper.

## Real maps
**Scatter between scans** (`repeatability.py`, after the test; `results/repeatability.txt`). 48 x 48 places per map, those used for the training disturbance left out. The joint network's scatter minus the colleague's, 95 % interval by resampling image lines:

| | All curves kept | Surest 60 % | Surest 40 % |
|---|---|---|---|
| Slow lever | -0.19 to +0.01 | -0.40 to +0.02 | -0.36 to +0.04 |
| Slow lever, soft areas | -0.47 to -0.18 | -1.03 to -0.41 | -1.15 to -0.37 |
| 10 kHz | -0.10 to +0.01 | -0.07 to +0.10 | -0.09 to +0.12 |
| 18 kHz | +0.17 to +0.34 | +0.08 to +0.22 | +0.01 to +0.18 |

Scatter contains the error of the topography, so it is an upper limit of the random error, and it is blind to a constant one. It must be read together with the height test: a contact at one fixed time also scatters little (18 kHz soft: 0.94 nm, joint 1.70, colleague's 1.47).

**The simulated nm are not shown on any real map.** On soft areas the real scatter is 1.83, 1.45 and 1.70 nm (slow, 10, 18 kHz), the median error in the tester's soft curves 0.41, 0.22 and 0.17 nm. Part of the difference is the scans themselves.

**Height test** (`height_test.py`, `results/height_test.txt`). Between the scans the feedback holds the lever at another height, so the contact height must change by the opposite of the topography. Correlation on the soft areas of whole maps (95 % interval about 0.01-0.02 each way); -1 is perfect:

| | Slow lever | 10 kHz | 18 kHz |
|---|---|---|---|
| Joint, first touch | **-0.70** | -0.60 | -0.44 |
| Colleague's, first touch | -0.68 | -0.57 | -0.47 |
| Joint, minimum | -0.54 | -0.68 | -0.56 |
| Colleague's, minimum | -0.61 | -0.68 | -0.55 |
| Lowest deflection | -0.60 | **-0.68** | **-0.66** |
| Moment when the force has risen | -0.32 | -0.61 | -0.67 |
| One fixed time for all curves (sample 220) | -0.37 | -0.51 | -0.60 |

- **Corrected after the test:** the lowest deflection was searched only 40 samples back from the rise. At 18 kHz this is too short: in 74 % of the soft curves the answer was the edge of the window. With 70 samples the correlation is -0.66 instead of -0.64; the other two maps do not change by more than 0.01 (`results/height_test_simple_marks.txt`).
- **What the test rewards:** a sharp feature that repeats, whether or not it is first touch. The last two rows are certainly not first touch and still score well at 18 kHz. So a value near 0 is bad, but a good value does not prove that the contact is right.
- **"The simple mark repeats better" holds only on the soft areas of WM0.8PTD.** On stiff areas it often takes a trough of the ringing, and it scatters by 5.7, 1.05 and 0.72 nm (slow, 10, 18 kHz; joint network 1.12, 0.48, 0.42).

**What the simulated 18 kHz curves lack.** Real soft curves have a shallow, wide dip (0.4-0.8 nm) and little ringing (0.04-0.13 nm). In five simple features only 5 % of them have a look-alike among the tester's curves. They also seem to be pressed deeper, about 21 nm against 6.6, but that depth is read with our own network, which is the thing in question. 

**Extra test, made after the two tests** (`results/extra_test_deep_18khz.txt`; limits written down before any curve was drawn, each method ran once). The tester made 300 soft 18 kHz curves with the jump and the ringing of the real ones, pressed 14.3-18.6 nm (80 % of them; true push):

| | Refused | First touch, nm | Push it measures (true 15.2 nm) |
|---|---|---|---|
| Joint network | 0 % | 0.19 / 0.5 | 15.2 nm |
| Colleague's, turning point given | 1 % | 0.45 / 1.1 | 15.6 nm |
| Colleague's, his own preparation | 7 % | 1.80 / 2.8 | 13.6 nm |
| Our older fit | 14 % | 1.01 / 2.4 | 14.2 nm |
| Simple mark | never | 3.04 / 4.8 | 12.2 nm |

- **Push, size of the jump and ringing do not explain the refusals.** Of the real curves inside the same limits 87 % are refused, here none.
- **The shape does differ:** from the lowest point to a quarter of the push the real curves take 48 samples (median), these 15. The real jump is about three times wider than in this set, and what makes it wide and shallow is not known. It could fit with the sticky neck that a microscopist of the team suspects; these are two observations, not an explanation.
- The joint network reads the push correctly here, so it supports the 21 nm, but weakly: only for curves like these, and the real ones are not. Only 17 of the 300 are pressed more than 20 nm, so the full real depth was not tested.
- The error on real soft 18 kHz curves stays unknown.

**The gentle force on soft 18 kHz curves** (`early_or_late.py`, 96 curves). The simulator fitted freely puts first touch at sample 188, the last low point before the steep rise is at 225: 11 nm apart. With contact forbidden before the low point the fit leaves 28.6 instead of 21.5 % of the signal and is worse in 94 % of the curves; the freer fit has the advantage by construction.

**How far first touch lies above the minimum.** On soft areas 34, 6 and 7 nm (slow, 10, 18 kHz, joint network). The only published measurement we found is 2-5 nm, on stiffer polyethylene of about 100 MPa and at lower speed (Morozov 2024). For a few MPa contact theory (JKR) gives 30 nm and more, so 34 nm is possible, not confirmed.

![Surface at zero force, expected error and soft areas on both WM0.8PTD maps](maps.png)

*Whole maps of WM0.8PTD: surface at zero force, expected error of first touch, soft areas. Refused pixels in orange. Data: Nanosurf.*

## Running the rest
- **The colleague's network:** his code is on his branch. Put it beside this folder, from the repository root: `git archive 0842d56 challenges/c1_15_contact_point_detection | tar -x`. Then `python predict.py --method colleague ...` (his whole program) or `colleague_turn` (turning point given). `weights/colleague_0842d56.pt` was trained by us with his unchanged code, because his branch holds no weights; his table came back within 0.02 nm. To make it again: `python contact_point_detection.py train` in his folder, then `--weights`.
- **Other methods:** `--method fit`, `marker`, `rov`, `lever`, `lever_published`.
- **Real maps:** files from the [challenge Drive folder](https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs): PS-LDPE ending in `12-31-40`, SBS-PS ending in `10kHz` and `SP0.06`. `python real_curves.py real.npz SLOW.nhf WM_10.nhf WM_18.nhf`, then `real_test.py`, `repeatability.py`, `height_test.py`, `figure.py`, `map_figure.py`; the usage is at the top of each file.
- **Training:** `make_waves.py`, `train.py`, `freeze.py`; 45 minutes for nine networks on one RTX PRO 6000. Our test: `cross_test.py --unseen`, hours on a few CPUs.
- **The tester's simulator and scoring:** `independent_test/` (needs numba as well).
- **Speed:** joint network 50-70 curves per second on 4 CPU threads, 7,850 on an RTX 6000 Ada.

**Run again from a clean copy, fresh installation:** the four commands of the README, the colleague's program, the marks of the height test on the whole maps, scatter and figure from the saved answers. Not run again: the training, the two tests, the networks on whole maps. After the tests the files were renamed and the training arguments taken out of the weights: on 288 real curves of each map `predict.py` gives exactly the same answers as the frozen version.
