# 1.27 Trust the fill: the image says how to fill its own holes

> **In one sentence:** can we fill the missing parts of a microscope image and say honestly how sure we are? On the hidden truth our fill is off by 5.3 % of the data range (best simple fill we sent there: 6.4 %) and 89 % of the true values lie inside the stated 90 % interval; but **for skipped lines on topography only 79 % do: there the stated uncertainty is too small and should not be trusted as it is.** On practice holes our error is 11 % below a distance-weighted average (14 % in the joint score of error and uncertainty) and, on skipped lines, 10 % below plain linear interpolation. The stated uncertainty is no more honest than that of the average.

| | |
|---|---|
| Status | All 122 images filled and scored by the organisers' server. Works for holes narrower than the features; the uncertainty on skipped lines is too small (86 % inside the 90 % interval, topography 79 %); a stopped scan cannot be continued |
| Data | Real: 122 AFM, PFM, KPFM and STEM images, 256 x 256 pixels, only as masked images from the organisers' server |
| Checked by a microscopist of the team | First row of the figure: one can tell that there are PFM domain walls, also across the skipped lines, but the height of a wall cannot be measured from the filled image |

## The problem
Microscopes lose data: lines are lost during scanning, scans stop early, dirt leaves holes. A filled image is useful only if it says which pixels are guesses. Asked: for every missing pixel a value and a standard deviation (std). There are five image sets and six hole types: skipped lines (50 % missing), thin lines (8 %), lakes (2-8 %), small holes (2 %), dropped pixels (30 %), stopped scan (last 30 %).

## What we did
1. **Measure how alike two pixels are** at every distance and direction, on the image itself (its covariance). Grain size, scan streaks and crystal periods are all in it; no formula is assumed.
2. **Two ways to measure it:** on the known pixels (good for noisy images) or on a smooth first fill (good for smooth ones). The program hides some known pixels and keeps the way that predicts them better.
3. **Fill** each missing pixel from 150 known ones with a Gaussian process (kriging). The same equations give the std.
4. **A neural network on top** (`learn.py`), trained to correct value and std, is not used (see "Why we believe it").

**Practice holes.** We laid the hole pattern of one image on another and scored only pixels that we had been given: 756 holes on 63 images. The network never saw the image it was judged on, nor one of the same place.

## Results
**Organisers' server, hidden truth** (mean of the five sets). Errors are shares of the data range. CRPS joins accuracy and uncertainty in one number; lower is better.

| | RMS error | Without stopped scans | CRPS | Inside the 90 % interval |
|---|---|---|---|---|
| Mean of the known pixels | 0.129 | 0.127 | 0.073 | 90 % |
| Biharmonic (smooth) fill | 0.081 | 0.048 | 0.052 | 74 % |
| Total variation fill | 0.064 | 0.051 | 0.038 | 79 % |
| Total variation fill with our std | 0.064 | 0.051 | 0.036 | 77 % |
| **Gaussian process (our answer)** | **0.053** | **0.041** | **0.029** | **89 %** |
| Gaussian process + network | 0.057 | 0.040 | 0.031 | 89 % |

**Practice holes, with tuned baselines** (`results/practice_baselines.csv`; mean over sets and hole types). The server was not asked about the weighted average.

| | RMS error | CRPS | Inside the 90 % interval | The same, skipped lines only |
|---|---|---|---|---|
| Biharmonic fill | 0.080 | 0.048 | 84 % | 86 % |
| Total variation fill | 0.063 | 0.036 | 84 % | 84 % |
| Distance-weighted average | 0.061 | 0.034 | 86 % (88 % before rescaling its std) | 88 % (93 %) |
| **Gaussian process (our answer)** | **0.054** | **0.030** | **88 %** | 84 % |

In CRPS we lead the weighted average by 14 % (95 % interval over images: 12 to 16 %) and total variation by 18 % (15 to 20 %); in RMS error by 11 and 15 %. The average covers the truth about as often as we do, and better on skipped lines. So our gain is **accuracy, not calibration**.

**Skipped lines: is plain linear interpolation enough?** We ran it, from line to line, on the 126 practice holes of this kind, the same holes and the same score as in the table above (`lines.py`; RMS error as share of the range, lower is better):

| | AFM height | PFM | topography | KPFM | STEM | mean |
|---|---|---|---|---|---|---|
| Practice holes | 22 | 22 | 52 | 12 | 18 | |
| Linear interpolation | 0.0144 | 0.0537 | 0.0239 | 0.0497 | 0.0915 | 0.0466 |
| Cubic interpolation | 0.0168 | 0.0701 | 0.0249 | 0.0644 | 0.1380 | 0.0628 |
| **Gaussian process (our answer)** | **0.0130** | **0.0487** | **0.0212** | 0.0491 | **0.0784** | **0.0421** |

We are 9 to 14 % better on four sets. **On KPFM it is a tie (1 %).** On this hole type the simple fills are about equal: linear 0.047, weighted average, biharmonic 0.046. Linear interpolation gives no uncertainty by itself.

**Where the uncertainty can be trusted, and where not** (Gaussian process, server)

| | skipped lines | thin lines | lakes | small holes | dropped pixels | stopped scan |
|---|---|---|---|---|---|---|
| RMS error | 0.036 | 0.028 | 0.061 | 0.046 | 0.031 | 0.117 |
| Inside the 90 % interval | **86 %** (topography 79 %) | 90 % | 89 % | 89 % | 88 % | 93 % |

- **Skipped lines: the std is too small.** Of the single practice holes of this type, 56 % have less than 80 % of the truth inside the 90 % interval (all types: 13 %).
- **A correction exists, on practice holes only.** We submitted one factor on the std per hole type, chosen for the best CRPS. One factor per hole type *and* image set, chosen for the coverage and tested on other images, brings skipped lines from 84 to 90 % (topography 77 to 90 %) and the bad holes of this type from 56 to 10 %, for a slightly worse CRPS (0.0297 to 0.0300 over all types). It is not in our submitted fills and was not tried on the server.
- **Flat stripes in STEM images with skipped lines** are no structure: a filled line is the average of the possible images, without pixel noise, and lies between measured lines that have it.
- **STEM: the std does not show where the error is larger** (correlation 0.05; 0.21-0.41 on the other sets). About 80 % of the squared error there is pixel noise (rough estimate), equal everywhere.
- **A stopped scan cannot be continued.** Beyond about one grain the fill fades to the mean (error 0.117; plain mean 0.140). The std grows to the spread of the part already seen, so new material below the stop is not covered: last row of the figure.

![Five practice holes, two of them failures, and all methods compared](fig.png)

*Blue: missing. Rows 1-3: the first practice hole of that kind, not chosen by result. Row 4: the grains below the stop are not recovered. Row 5: the worst of all 756 holes, 36 % inside the 90 % interval; a bright region begins just below the stop, and the method did not foresee it. Below: all practice holes, with tuned baselines and the distance-weighted average; black lines: range of the middle 80 % of the single holes.*

## Why we believe it
- **The choice between the two methods is not tested independently.** We planned to submit the network and changed to the Gaussian process **after** seeing the server's scores. Practice holes do not separate the two: equal RMS error (0.054), CRPS 0.6 % better for the network (95 % interval: 1.5 % better to 0.6 % worse). On the server they differ only in stopped scans, mostly STEM (3 images: 0.13 against 0.21). With the network the scores would be 0.057 and 0.031, still better than every baseline there.
- **The Gaussian process itself was not tuned on the server.** Its settings were fixed on practice holes and it was sent once. We never asked for the error maps, which show the truth.
- **Tuned baselines** (`baselines.py`, `weighted_average.py`, practice holes only). They get the same known pixels and the same help as our method: hidden known pixels set, per image, their std, the smoothing of total variation and the width of the weighted average. Without this help total variation has CRPS 0.038 instead of 0.036: part of its poor coverage on the server is our simple choice of one std per hole type. The weighted average was added after our answer was fixed.
- **Public truth not used.** The AFM-height and PFM images are example scans of the public DTMicroscope repository. We never opened it.

## Limits and open doubts
- **Question for the organisers: the same place in two images.** All ten KPFM images form five pairs, shifted by at most 2 pixels (correlation 0.61-0.91; other images: at most 0.23). For each image, 49-98 % of the hidden pixels are visible in the partner. Some AFM-height, PFM and STEM images overlap too (`twins.py`). Is this intended, and may a method use the partner? Ours does not. We infer the pairs from correlation only.
- **Too smooth.** The fill is the average of the possible images. Do not measure roughness, grain size or wall width inside wide gaps, nor the height of a domain wall, even across skipped lines. We did not measure wall sharpness. **The challenge asks for sharp domain walls and lattices; our fills are too smooth for them, so this requirement is not met.**
- **Lattice (STEM).** A vacancy or a grain boundary inside a hole would be filled as perfect crystal. Is the stated std enough warning?
- **One covariance per image:** two different regions get the same texture.
- **Few images:** one to nine per set and hole type; no error bars on the server numbers.
- **Levelling.** The organisers level each line by its median, perhaps using the missing pixels too. Would a real interrupted scan allow that?
- **What should the std describe?** Ours is for the next noisy measurement, not for the true surface. Which one does a microscopist want?

## How to run it
1. Python 3.12 with numpy, scipy, scikit-image, matplotlib and torch; `gradio_client` for the server.
2. Data: `get_data(name, "data/1.27/masked")` in the organisers' `scoring_client.py`, for the five sets. `submit.py` expects their repository in `ext/2026_ML_for_Microscopy`. The variable `ROOT` sets another main folder.
3. `python lines.py` gives the table of skipped lines and the corrected std from the saved practice holes (34 s; output in `results/skipped_lines.txt`).
4. `bash run.sh` does everything except the server (our estimate: 1.5 hours with a GPU). Results go to `outputs/1.27`. Our answer alone needs no training: `gp_auto(image, missing)` in `common.py`, about a second per image on a GPU.

Our filled images (value `<name>__mean` and std `<name>__std` for each of the 122 images) are in `fills_gp_float32.npz`, rounded to float32 (largest difference from the fills we sent: 1.2e-6 of the image's std).

Run again from a clean copy: the fills of all 122 images (identical), the search for repeated places, the tuned baselines, the figure. The weighted average and the table of skipped lines use the saved practice holes. Not run again: making the practice holes, the training, the server scoring.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data, masks and scoring: challenge 1.27, A. Raghavan and colleagues, University of Tennessee ([repository](https://github.com/KalininGroup/2026_ML_for_Microscopy), MIT licence; no separate licence is stated for the images, which appear in our figure).
- Gaussian processes for sparse probe-microscope scans: [Kelley et al. 2020](https://doi.org/10.1002/smll.202002878). Known-hole comparison where total variation did slightly better than a Gaussian process, on synthetic images: [Reddy and Kalinin 2026](https://arxiv.org/abs/2609.10638).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
