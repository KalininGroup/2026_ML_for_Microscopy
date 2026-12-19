# 3.7 Twin versus reality: the hidden parameters of an instrument

> **In one sentence:** from three kinds of recordings we recover 9 of the 11 hidden parameters of a simulated microscope almost exactly (mean score 85.8 of 100); the last two, Cc and dE, cannot be separated with these data, and we show why.

| | |
|---|---|
| Status | Solved as far as the data allow. Answer for the mystery instrument ready, not submitted. Real-data track not attempted |
| Answer file | [`submission/mystery-A.profile.json`](submission/mystery-A.profile.json): our values of the 11 parameters, as a TEM-view profile |
| Data | Simulated: the organisers' "mystery" recordings (5 TEM images of gold, a diffraction pattern, a STEM image of SrTiO3) |
| Checked by a microscopist of the team | asked what to free first when the mystery STEM image does not fit fully: a few nm of defocus. Our fit with focus and Cs left free gave 1.025 instead of 1.038 (see the doubts below); the text below stays |

## The problem
A *digital twin* is a simulator set up to behave like one real instrument. To trust it, one must know the instrument's true values: aberrations, magnification error, camera length, scan distortion and so on. Here a twin with secret values made some recordings, and we must find the values.

## What we did
1. Make the same recordings on the simulator TEM-view with trial values, and change the values until only counting noise is left.
2. Start with the recording that shows a parameter best: diffraction for camera length and ellipse; STEM for magnification, source size and scan distortion; the focal series for spherical aberration (Cs), convergence and focal spread.
3. Finish with one joint fit, using the correct statistics of counted electrons (Poisson). A simpler measure, the difference of square roots, gave a small constant error in the convergence.

TEM-view's own calibration tool fits one kind of data at a time. A joint fit uses each recording for everything it can tell.

## Results
We made 24 new instruments with random hidden values, recorded the same data with noise, and scored our answers with the organisers' scorer (100 = exact).

| | Mean score | Worst of 24 |
|---|---|---|
| Default instrument, no fit (value given by the organisers) | about 5 | |
| Middle of every allowed range, no fit (`midpoint.py`, the same 24 instruments) | 11.9 | 1.4 |
| **Ours** | **85.8** | **79.7** |

| Parameter | Score | Parameter | Score |
|---|---|---|---|
| Spherical aberration Cs | 99.8 | Source size | 99.6 |
| Magnification | 99.4 | Scan aspect | 99.2 |
| Camera length | 99.5 | Scan shear | 99.7 |
| Ellipse, size | 98.7 | TEM convergence | 89.1 |
| Ellipse, angle | 96.9 | **Cc / dE** | **42.8 / 18.5** |

For dE the middle of the range scores 23.2 on the same 24 instruments, more than our 18.5: these data tell nothing about dE alone, and our expected-score guess did not pay off for dE.

![Mystery recordings, fitted twin, and the valley of Cc and dE](fit.png)
*Left: the mystery recordings (top) and the fitted twin without noise (bottom). Right: every point of the blue line gives the same images. The data choose the line, not the point on it.*

**Why Cc and dE cannot be found.** Chromatic aberration (Cc) and the energy spread of the beam (dE) blur an image only together, through the *focal spread*. All recordings are at 200 kV, so many pairs give the same images. We measure the focal spread well: the typical error on the 24 instruments is 0.013 nm (worst 0.085) on values of 2 to 9 nm. To separate the two, a laboratory changes the high voltage in small steps (1 kV in total) and follows the focus, or records an energy-loss spectrum.

**Mystery instrument:**

| Cs (mm) | Convergence (mrad) | Magnification | Camera length | Ellipse | Ellipse angle (°) | Source size (Å) | Scan aspect | Scan shear (°) |
|---|---|---|---|---|---|---|---|---|
| 2.327 | 0.106 | 0.969 | 1.047 | 0.034 | 24.1 | 0.868 | 1.040 | -0.69 |

Focal spread 3.88 nm, assuming the default stability of the high voltage (1e-6) and of the lens current (0.5e-6). We submit Cc 1.667 mm and dE 0.485 eV: guesses with the best expected score in our model (Cc and dE spread evenly over their ranges), **not measurements**. They are chosen one by one, so together they do not give 3.88 nm (orange point). For real use one should take a pair on the blue line instead.

## Why we believe it
- The 24 test instruments were drawn after the method was fixed.
- The fit is judged by what is left: 1 means only counting noise. The mystery TEM series reaches 1.002.
- On earlier sets of 12 to 24 other instruments, earlier versions scored 84 to 86. The result is stable; we do not claim that the last version is better.

## Limits and open doubts
- **The STEM image of the mystery data does not fit fully.** What is left is 1.038, above all our own 24 instruments (0.991-1.014). The challenge does not state the focus and the remaining Cs of that image. Letting the fit choose them gives 1.025 and moves the source size from 0.87 to 0.85 Å, nothing else. We kept them fixed, because on our own instruments freeing them made the source size worse. A microscopist of the team would also suspect defocus first. *To ask the organisers: at which focus and Cs was it recorded?*
- **Diffraction gives 0.90, below 1.** Our own instruments show the same (0.79-0.92). Probably the many pixels with almost no counts, where this measure is not exactly 1; we did not prove it.
- **The method knows the specimen atom by atom.** TEM-view always images the same noise-free object. On a real microscope the specimen is unknown, and this fit would not work as it is. Published calibrations use quantities that do not need it, such as ring positions.
- **What a check on the real-data track would test (not run).** Only quantities that do not need the specimen: the positions of the diffraction rings (camera length and ellipse), the positions of the Thon rings in the Fourier transform of each focal-series image, on amorphous areas (focus and Cs), and how fast these rings fade at high frequency, the Thon-ring envelope (focal spread and convergence). The twin passes if it puts the rings in the same places and makes them fade at the same frequency. The envelope gives the focal spread only, so Cc and dE would still not be separated.
- **Same simulator on both sides.** The score shows that we can invert TEM-view, not that TEM-view describes a real instrument.
- **Convergence** is the weakest of the nine (worst case 46 of 100), when the focal spread is large and hides its effect.

## How to run it
Clone the [kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026) and [TEM-view](https://github.com/Advanced-EM/TEM-view) (at commit 54f8bba, the `TEMVIEW_COMMIT` set in the kit's notebooks; needs Node.js 20) into `ext/` at the repository root, and create `outputs/3.07/`. The mystery recordings come with the kit. In this folder:

- `python twin.py mystery`: the answer, `outputs/3.07/mystery-A.profile.json`, a few minutes.
- `python twin.py check 24 12 9000`: the 24 test instruments, 12 processes, about 2.5 minutes each.
- `python figure.py`: the figure, 5 seconds.

Checked for this page: `figure.py` was run from a copy of the folder; the tables were recomputed from the saved results (the 24 test instruments with their scores: `results/check_24.json`). The fits were not repeated. The other scripts are explorations.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- TEM-view and kit: R. dos Reis, Northwestern University (free use for the hackathon, see its licence).
- Voltage series for chromatic aberration: [Börrnert et al. 2019](https://arxiv.org/abs/1910.00480). Calibration of a real STEM from live data: [Weber et al. 2024](https://arxiv.org/abs/2403.08538).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
