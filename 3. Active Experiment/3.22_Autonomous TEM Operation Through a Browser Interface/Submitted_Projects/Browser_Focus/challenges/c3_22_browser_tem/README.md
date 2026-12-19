# 3.22 A program that focuses the browser TEM by looking at its picture

> **In one sentence:** using only screenshots, mouse and keys, a program judged the focus from the fringes at the edge of a gold particle and ended 0 to 5 nm from the wanted focus in 10 of 10 new random starts; this needs one correction of 24 nm, measured once against the printed number, and **without it only 1 of 10 ended inside the goal of ± 20 nm**. A simpler rule that was told the direction and size of a wheel notch also made 10 of 10, less exactly (up to 15 nm off).

| | |
|---|---|
| Status | one lab of ten done, both steps; one particle, one magnification in the runs; a second lab (astigmatism) was tried and not achieved |
| Data | the public simulator https://cab-ucf.github.io/tem/ (simulated), lab `03-au-hrtem` |
| Checked by a microscopist of the team | the particle is at Scherzer focus in the third picture of the figure, top row (label -35 nm), not in the second (label -60 nm, where the lab says passed): focus counts from the exit face of the particle |

## The problem
Most microscopes are operated by a person who looks at a screen and turns knobs. The challenge asks for an agent that does the same on UCF's browser simulator: it uses the existing controls, decides from what it sees after each action, and checks the goal.

The lab asks for two things. First, "Scherzer focus (-60 ± 20 nm)": the small underfocus at which the lens shows a wide band of detail with one sign of contrast. Second, a spread beam, for coherence. The simulator judges each step.

| The challenge asks for | What is here |
|---|---|
| A runnable agent on the existing controls | yes: FOCUS, INTENSITY, the camera window, the list of labs |
| Next action decided from what is seen | yes: focus from the microscope picture; beam from the current shown on the screen |
| A short demonstration with a check of the goal | yes, below |
| Response when the first adjustment fails (optional) | yes: the first turn often goes the wrong way; the program sees it and reverses |

![Recorded run](runs/demo_image.gif)

*One recorded run. Right: the last focus picture, and the brightness across the particle edge (grey) with the best computed edge (red). The focus label is on the screen, but the program gets only the camera picture.*

## What we did
1. **Look.** Cut the camera picture out of the screenshot, read its scale bar, find the two clearest straight edges of the particle and average the brightness along them.
2. **Judge.** Compare this with computed edges: a sharp step seen through a lens at defocus -800 to 800 nm (wave optics, 200 kV, spherical aberration from the lab text). The height of the step was fitted to the first measurement, without the label. The best match gives size *and* sign of the defocus: under focus the bright line is outside the particle, over focus there is one on each side of a dark line.
3. **Turn and look again.** The program does not know the direction or size of a wheel notch. It learns both from the pictures, and stops when two pictures agree within 8 nm of the target.
4. **Spread the beam.** Turn INTENSITY so that the screen current falls, until the instruction says the lab is complete.

No language model is used. On the screen the program reads the wanted value, the names of the knobs and the scale bar; for step 2 also the beam current and the instruction. The FOCUS value is read by the test for its record, not given to the program: from the first look to the stop no text is read. The voltage and the formula for the aberration stand on the screen, but we typed them in.

## Results
**Does the picture carry the focus?** We measured this first, with 21 focus settings from -150 to 150 nm, two exposures and two magnifications. Yes: the picture follows the label with a scatter of 1.4 to 3.7 nm (standard deviation), but always 24 nm more under focus.

**New runs.** The rule was then fixed and run from 10 new random starts (-550 to 510 nm, eight of them over focus). All methods got the same start commands; the uneven wheel makes the starts differ by up to 50 nm.

| Method | Ended within 20 nm of -60 nm | Distance, median (largest) | Simulator's verdict "passed" |
|---|---|---|---|
| **By the picture** | **10 of 10** | 0 (5) nm | 10 of 10 |
| By the picture, 24 nm not corrected | 1 of 10 | 25 (30) nm | 4 of 10 |
| Least contrast, then a blind turn of 5 notches (about 60 nm) | 10 of 10 | 2.5 (15) nm | 10 of 10 |
| By the printed number (our earlier program) | 10 of 10 | 5 (5) nm | 10 of 10 |
| Most picture contrast (plain autofocus) | 0 of 10 | 570 (1085) nm | 1 of 10 |
| No action | 1 of 10 (started inside) | 475 (570) nm | 1 of 10 |

![Results](result_image.png)

*Top: start and final pictures of the first of the ten starts. Bottom left: the measurement before the runs. Bottom right: where every run ended.*

**How finely can the picture tell?** In 41 new pictures within 150 nm of zero, picture minus label was -24.3 nm with a scatter of 1.6 nm. So the picture repeats to about 2 nm, ten times finer than the lab asks.

**A simpler rule passes too.** The picture has the least contrast close to focus; find it, then turn 5 notches. On other starts, not in the table, it passed 6 of 6 finished runs; two more we stopped before the end. The lab can thus be passed without computed edges, only less exactly and with about twice the looks (9 to 12 against 4 to 6). But contrast does not show the side: this rival was told the direction and the size of a notch, which our program learns, and its last turn is blind. It needs no 24 nm, partly by luck: the least contrast comes a little under the focus of the particle, which hides most of the shift. We added it after the other runs, from the same start commands.

**Where the 24 nm come from.** The label counts focus from the top of the 10 nm support film. The particle hangs on the other side, and the simulator sends the wave on from the far end of the particle. Its public code, read after we saw the shift, gives this particle a diameter of 14.6 nm: 10 + 14.6 = 24.6 nm, and we measured 24.3.

**Which focus is the true one?** For the lab, the label. For the particle, the picture: when the lab says "passed" at -60 nm, the particle is at -84 nm. A user who wants the particle at -60 nm should stop at a label of about -36 nm, as our "not corrected" version does. A microscopist of the team agrees: focus counts from the exit face of the particle.

**Why most contrast fails.** Contrast keeps growing up to the largest focus we measured (705 nm), where the fringes are wide. No better search would save this rule.

**The verdict alone is not enough.** It also says "passed" when a run stays 2 s inside the goal on its way and ends outside. This happened in 3 uncorrected runs and 1 contrast run.

**Whole lab.** From 7 further random starts (-365 to 525 nm) the program completed both steps 7 of 7 times, ending at labels of -55 to -65 nm. A later repetition from 7 more starts (-490 to 400 nm) gave 7 of 7 again. The second step is easy: one or two notches, and the first direction tried was always the right one.

## Limits and open doubts
- **The 24 nm belong to this particle.** Another particle needs its own value. On a real microscope one would focus on the particle itself and not need it.
- **Easy object.** Straight, sharp edges of a strong particle. Without such an edge the program has nothing to measure. Far from focus the value gets rough (63 nm off at -705 nm), enough for the direction only.
- **One misreading.** In 1 of the first 50 runs the scale bar was read ten times too large. It fell in a run that does not use the picture. The program now asks for two equal readings; that guard is in the whole-lab runs and the least-contrast row, not in the other rows.
- **Step 2 is not judged from the picture.** The angle it asks for is shown nowhere. The last picture is dark and noisy: the program does not lengthen the exposure, as the lab advises.
- **Astigmatism lab (`02`) not achieved:** in 33 settings we found no rings in the Fourier transform to measure.
- The program needs a 1600 x 1000 window and the page as it is now.

## How to run it
Python 3.10 and a browser with hardware graphics:
`pip install playwright opencv-python-headless rapidocr-onnxruntime matplotlib pillow scipy`, then `playwright install chromium`

- `python agent_image.py demo 900`: one recorded run, 2 minutes.
- `python agent_image.py trials 10 11`: the table, about 1 hour; `python figure_image.py runs/image_seed11.json` prints its numbers and draws the figure.
- `python agent_image.py rival 10 11`: the least-contrast row; `python agent_image.py lab 7 12`: the whole lab, 10 minutes each.
- `python sweep.py`: the measurement before the runs.
- `agent.py`, `figure.py`: the earlier program that reads the printed number; its records are `runs/trials_*.json`.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Simulator: University of Central Florida, [page](https://cab-ucf.github.io/tem/), [code](https://github.com/cab-ucf/tem_sim) (version 73e6251), GPL-3.0. No code copied; the animation shows its screen.
- Playwright, RapidOCR, OpenCV (Apache-2.0), ONNX Runtime (MIT), NumPy, SciPy (BSD-3-Clause), Matplotlib (PSF-based), Pillow (MIT-CMU).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
