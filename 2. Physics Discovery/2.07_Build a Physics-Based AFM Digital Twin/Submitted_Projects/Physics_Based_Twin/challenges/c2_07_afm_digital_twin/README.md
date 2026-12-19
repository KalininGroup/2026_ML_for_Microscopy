# 2.7 A physics-based twin of an atomic force microscope

> **In one sentence:** a Python model of tapping and contact mode predicts the error signal of 20 held-out settings on a real grating with a median error of 0.39 nm; the microscope repeats itself within 0.37, and predicting a perfect loop is off by 0.94.
> **The gain over a perfect loop comes from the feedback loop, not from the tip-sample force:** the same loop on a hard wall, without any force law, gives 0.43, so the force law adds only about 10 %; the mean of the 6 most similar measured lines gives 0.39. The phase is not predicted, and the fitted tip is 6 times blunter than in the distance curves.

| | |
|---|---|
| Status | working twin, Python API and a page for the browser; feedback confirmed on real data, forces and phase not |
| Data | real: 60 scan settings and 15 distance curves on a grating, 30 curves and a grid of scans on an AlScN film |
| Checked by a microscopist of the team | the fitted force numbers are only effective parameters; they should not be considered physical properties |
| Please check first | do the distance curves on the grating reach contact? Our force numbers rest on them (doubt 6) |

**Try it:** open `afm_twin.html` (no installation, no network) and change setpoint, gain, tip radius or speed.

## The problem
In tapping mode a vibrating lever touches the surface once per cycle. A feedback loop moves the tip to keep the amplitude at a chosen value, the setpoint. What it fails to correct is the *error signal*. Setpoint, gain and speed are chosen by trial; a twin lets one try them first.

## What we did
1. **Force:** attraction, elastic contact, viscosity, and an energy lost at every touch.
2. **Lever:** we follow the slow change of amplitude and phase, not each of the 300,000 oscillations per second.
3. **Instrument:** feedback, limited speed of lock-in and piezo, noise. Contact mode is checked against theory only.
4. **Calibration:** 7 effective numbers of the force from 10 distance curves; 6 of the instrument (loop gain per unit, piezo speed, tip bluntness, stripe width, two delays) from 37 scans, where we also measured depth, pitch, noise and free phase.
5. **Test:** the 20 settings set aside by the authors of the data. Every method gets the position of the stripes and one shift, offset and slope per line.

## Results
Median error over the 20 held-out settings, low is good:

| | Height (nm) | Error signal (nm) | Trace against retrace (nm) | Phase (degrees) |
|---|---|---|---|---|
| **Twin** | 2.8 | **0.39** | **0.4** | 9.9 |
| Same loop, hard wall, no force law | 3.0 | 0.43 | 1.1 | 12.9 (constant) |
| Mean of the 6 most similar measured lines | 6.7 | **0.39** | 1.0 | 9.1 |
| Most similar measured line | 3.0 | 0.62 | 1.3 | 11.4 |
| Surface widened by the tip, perfect loop | **2.5** | 0.94 | 1.7 | 12.9 (constant) |
| *The microscope, one line earlier* | *1.7* | *0.37* | *0.4* | *2.8* |

- **The feedback loop does most of the work; the force law adds little:** the twin beats the hard wall in 15 of 20 settings (paired Wilcoxon test, p = 0.01), by about 10 %. With the tip as sharp as in the distance curves it is worse than the hard wall (0.48).
- **Against measured lines:** no difference in the error signal from the mean of 6 (11 of 20, p = 0.26). The twin is better in trace against retrace (14 of 20).
- **Height:** no gain over simple geometry. **Phase:** no better than a constant (9 of 20) and worse than the mean of 6 lines; off by up to 112 degrees, at the lowest setpoint.
- **Unstable loop:** only 4 of the 60 settings oscillate (noise on the flat parts above 0.5 nm). The twin finds the 2 held-out ones and misses the 2 calibration ones, with no false alarm. Too few to call it a warning system.

![Twin against the grating](grating.png)
*Top: the held-out setting with the median error. Bottom left: the gain read from the lines follows the typed one on the grating, not on AlScN. Bottom right: errors with one correction taken back (1 = the twin).*

**What limits the prediction?** One test per candidate:

| Candidate | Finding |
|---|---|
| Feedback gain | **The largest.** Height and amplitude give it without a force model: 127 nm/s per nm for each unit typed. One gain for all settings: 0.53 |
| Energy lost at touch | **Matters.** An energy balance on the curves gives about 16 nN nm per touch, whatever the amplitude. Phase error on 5 unseen curves: 8.2 to 5.3 degrees; copying the nearest curve gives 1.8 |
| Amplitude calibration | **Matters for the phase.** The recorded amplitude falls 1.2 to 1.45 nm per nm of approach (fit: 1.35); on a hard sample it should be 1. Uncorrected, the phase error is 18 degrees |

**AlScN film: the twin is worse than simple baselines.** Phase error on 20 unseen curves 6.5 degrees, against 5.5 for copying the nearest. With nothing fitted on the scans, the size of the error signal is wrong by a factor of 1.6-1.7, against 1.1 for a regression on measured scans.
At 4 lines/s the loop ran at about 15,500 nm/s per nm whether 10, 30 or 50 was typed. Either the typed gain was not applied or the labels in the file are wrong. At lower speeds the gain cannot be read.

![What the twin shows](twin.png)
*Simulation. Grey: a flat patch, ten times softer and twice as sticky: visible in the phase when tapping (qualitative only: the twin does not predict the measured phase), a false hole in contact mode.*

## Why we believe it
- The gain test finds the right value in simulated lines (1300 to 15,600, within 2 %).
- Resonance, ring-up, van der Waals force, jump to contact and pull-off agree with theory within 1 %, thermal motion within 3 %. Without the energy loss, the fast model agrees with the integration of every oscillation in 150 of 150 random cases.
- The authors of the data also find that the phase needs an extra loss, and that light tapping becomes unstable where their own twin stays stable ([arXiv 2607.05758](https://arxiv.org/abs/2607.05758)).

## Not sure, please check
1. **Effective numbers, not physical properties** (confirmed by a microscopist of the team). We apply this to the effective modulus, the attraction and the tip radius of the fit. The fit wants a tip 6 times blunter than in the curves, and 6 is the largest value we offered: with 13 the phase fits better still and the error signal worse. The change from attraction to contact moved from about 40 nm to above 52 nm, which by the exponent of a published rule ([Santos 2015](https://arxiv.org/abs/1506.03584), another lever, on mica) means only 1.2 to 2 times blunter. An image of the tip would tell.
2. **The loss is simplified.** Integrating every oscillation with a pull over 1 nm gives the same regime (attractive or touching) in only 38 of 48 cases (grating) and 78 of 90 (AlScN). Water bridge or adhesion? Curves in dry nitrogen would tell.
3. **Forces are not checked:** no instrument measured them. The fitted effective modulus (about 1 GPa) is not that of the solid.
4. **Amplitude or height scale?** A height scale 25 % too short would give the same slope. We read a depth of 101.8 nm: what is the nominal one? And the real bandwidth of the piezo? From 4 to 24 kHz the error signal fits equally well.
5. **Not a blind test.** Some held-out lines were seen in plots during development. The hard wall, the mean of 6 lines and a corrected depth (101.8 instead of 98.4 nm, from calibration lines) were added after the first test; the twin went from 0.37 to 0.39. No number was fitted on held-out lines.
6. **Do the grating curves reach contact?** The data authors call all 15 "far-field", without contact numbers. In our reading of their files the phase falls below 90 degrees (repulsive side) in 10 of the 15, and our 7 force numbers rest on 10 of these curves. If the authors are right, those numbers mean little; the feedback result stays.
7. **Which lever?** The paper calls the grating set Multi-75, a name that suggests about 75 kHz; the file header gives 297 kHz and 24.5 N/m. We used the header.
8. One grating, one lever, one speed (1 line/s); the test settings resemble the calibration ones.

## How to run it
```bash
pip install -r requirements.txt     # Python 3.12; node only for the check of the page
bash run.sh                         # downloads the data (0.7 GB), fits, tests, draws, builds the page
```
15 minutes with 4 processes. The whole script was run from a clean copy with these versions; all numbers here come from that run (the data archive was downloaded beforehand with the same command). The page was tested offline in a headless browser.

```python
from twin import Lever, Sample, Loop, Twin
t = Twin(Lever(k=24.5, f0=297e3, Q=471), Sample(E=1, R=10, H=0.76, gap=0.6, loss=18, reach=0.4), Loop(gain=5000))
line = t.scan(height, A0=20, setpoint=0.7, rate=1)        # height, amplitude, phase, peak force; trace and retrace
```

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data, also the lines drawn here and in the page: Liu, Slautin, Mercer, Maria, Kalinin 2026, [Zenodo](https://doi.org/10.5281/zenodo.25200872), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Loop: [Keyvani 2019](https://doi.org/10.1007/s11071-019-05079-2). Energy balance: [Cleveland 1998](https://doi.org/10.1063/1.121434), formula from [Charlaix and Ciccotti](https://arxiv.org/abs/0910.4626). Geometric image: [Villarrubia 1997](https://math.nist.gov/pub/spm_morph/paper.pdf).
- Challenge: Boris Slautin (University of Tennessee).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
