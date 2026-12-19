# Reconstructing AFM force curves from fewer readings

[Team](#team) · [Experimental results](#results-on-the-microscope) · [Methods](docs/methods.md) · [Run the code](#run-the-code)

In WaveMode, an atomic force microscope records a force curve at every pixel as the probe approaches and pulls away. We kept every pixel and reduced the number of readings per curve.

**With 50 of 150 readings, we recovered 98.14% of curves within our study limits** on one 20 kHz SBS polymer scan. Evenly spaced readings reached 92.24% at best.

![Simulated force against probe travel. Thirty retained points in green, original and rebuilt curves above, signed prediction errors below.](figures/curve.svg)

*Simulation with 30 of 150 readings.* The probe approaches from right to left, then withdraws along the lower branch. The lower plot shows the error after rebuilding 120 missing readings.

## Why the sampling positions matter

![The same simulated withdrawal at two sampling patterns. Every fifth reading misses the bottom by 1.15 nN. The guided pattern retains it.](figures/selection.svg)

Both patterns keep 30 readings. The dots show which ones. The dashed reconstruction on the left misses the bottom of the dip. The pattern on the right captures it.

We learned **one sampling pattern per fit** from 512 complete examples. We reserved positions where the maximum and late minimum usually occurred. We chose the remaining positions to reduce uncertainty elsewhere.

Linear regression filled the gaps. A mathematical technique called singular value decomposition (SVD) helped the model focus on patterns shared across curves. The model never trained on the curve it was asked to reconstruct.

## Results on the microscope

**SBS polymer · 20 kHz · 256 × 256 pixels · one forward map**

We hid readings from complete recordings and checked each reconstruction against the original. A curve had to meet all four [study limits](docs/methods.md#deciding-whether-a-curve-was-recovered).

| Error | Limit |
|---|---:|
| Root mean square across the curve | 0.15 nN |
| Largest miss at any reading | 0.50 nN |
| Difference in maximum force | 0.10 nN |
| Difference in the lowest force during the second half | 0.10 nN |

The last feature is the **late minimum**. Interpreting it as adhesion requires separate validation.

![Whole-curve pass rates for every uniform starting position. At 30, 50 and 75 readings, the best uniform rates were 55.88%, 92.24% and 96.51%. Guided sampling reached 88.35%, 98.14% and 99.90%.](figures/validation.svg)

At 50 readings, 64,314 of 65,536 curves met all four limits. The grey dots show every possible uniform start. The green dot shows our result. [All 13 patterns](results/offsets.csv)

### What happens if we tighten the limits?

Each method kept 50 of 150 readings. We rescored the same reconstructions without retraining, lowering all four error limits together.

| Allowed error | Best uniform | Physics-guided |
|---|---:|---:|
| Original limits | 92.24% | **98.14%** |
| 25% lower | 78.50% | **96.68%** |
| 50% lower | 49.10% | **92.55%** |

With all four limits halved, **60,652 of 65,536 curves** still met every limit on this scan. The best of the three uniform starts recovered 32,180. [Counts for each start](results/thresholds.csv) · [Exact limits](docs/methods.md#tighter-error-limits)

### How far off were the missing readings?

Only predicted positions contribute to the errors below. We excluded the readings copied from the original.

| Readings kept | Predictions evaluated | Mean absolute error | 95th percentile |
|---:|---:|---:|---:|
| 30 | 7,864,320 | 0.0613 nN | 0.1641 nN |
| 50 | 6,553,600 | 0.0440 nN | 0.1106 nN |
| 75 | 4,915,200 | 0.0379 nN | 0.0980 nN |

**Sampling mattered more for the dip than for the average missing reading.** At 30 readings, compared with keeping the first reading and every fifth one thereafter, the mean absolute error fell by **10.7%** at missing positions and **56.8%** for the late minimum (0.0545 to 0.0235 nN).

<details>
<summary>Where did uniform sampling do better?</summary>

With that same starting position, 22,635 pixels met all four limits only with guided sampling. Another 1,139 met them only with uniform sampling. Both methods missed 6,497 curves.

For the late minimum alone, 11,880 uniform and 4,936 guided reconstructions missed the 0.10 nN limit. At a looser 0.50 nN tolerance, the order reversed, with 267 uniform and 340 guided misses. [Paired counts at nine tolerances](results/paired.csv) · [Original comparison](results/map.csv)

</details>

### Six scans, six separate fits

Across six 20 kHz SBS scans, guided sampling with linear regression recovered **99.67%** of held-out curves. We kept 75 of 150 readings and tested 512 curves per scan.

<details>
<summary>Compare the five reconstruction methods</summary>

| Reconstruction | Sampling | Within limits |
|---|---|---:|
| Linear regression with SVD | Guided | **99.67%** |
| Linear regression with SVD | Uniform | 97.07% |
| Fourier interpolation | Uniform | 87.86% |
| Residual neural network | Uniform | 77.00% |
| Variational bottleneck network | Uniform | 0.13% |

The first two rows isolate the sampling choice. The uniform comparisons use the same inputs, averaging both alternating patterns. [Counts per scan](results/within_scan.csv)

</details>

## Storing the curves

In a separate offline test, we reduced storage for the **16-bit deflection channel by 89.4%** across four SEBS polymer scans and one silicon scan. This figure covers both scan directions and includes the model, sampling positions and full copies. Other channels are excluded.

![Storage for five scans. The original deflection channel used 94.90 MB, lossless coding 47.47 MB, SZ3 alone 17.16 MB and our method 10.04 MB. Worst error was larger with our method.](figures/storage.svg)

Here the model learned from **512 incomplete curves per scan**. We showed it a different half of the readings across groups. Every position appeared in 256 examples. Overlapping readings let us estimate which values change together.

We compressed half the readings with [SZ3](https://github.com/szcompressor/SZ3), decoded them and predicted the rest. SZ3 alone kept the worst error smaller. Our method saved more space.

We checked each decoded curve against the full recording. **0.53% needed a full copy.** This safeguard depends on having the original scan.

<details>
<summary>Storage counts and prediction error</summary>

Of 655,290 valid curves, 99.47% met all limits before correction, averaged over three runs. Predicted readings on compressed curves had a mean absolute error of 0.088 nN. Another 70 curves lacked usable baselines and were kept without scoring. [Byte counts by run](results/storage.csv)

</details>

## Can we reconstruct at a frequency we never trained on?

We trained on **20, 40 and 80 kHz** SEBS recordings. At **60 kHz**, we gave each network 25 alternating readings and asked it to predict the other 25. Adding features that describe contact, relaxation and probe motion raised the pass rate from **50.06% to 55.02%**.

![Leave-one-frequency-out tests. A guided network improved on the standard network at all four frequencies. Each row holds out a different frequency.](figures/transfer.svg)

Each row leaves one frequency out of training. At 60 kHz, the guided network reached 44.33% with one alternating pattern and 65.70% with the other. **55.02% is the average.** [Both starting positions](results/transfer.csv)

With **no readings at the target frequency**, none of [28 predicted mean curves](results/mean_curves.csv) met all four limits. A simpler prediction worked better. Across four held-out tests the average miss was 0.064 nN for median maximum force, versus 0.167 nN for always predicting the 5 nN setpoint. The late minimum was harder to predict (1.605 nN). Each frequency had one scan and the drive amplitude also varied. [Scan medians](results/properties.csv)

## Data availability

At Nanosurf’s request, we keep the original AFM recordings confidential. We also exclude individual curves, material maps, calibration files and trained model weights from this repository.

We tested reconstruction on recordings at **20, 40, 60 and 80 kHz**, leaving one frequency out of training at a time. You can check the [results for each frequency](results/transfer.csv) and [run the method on your own curves](docs/reproduce.md#supply-a-force-matrix). Repeating the exact experiments requires the original recordings.

## Run the code

From a clone with Python 3.12 in a fresh environment, run

```bash
python -m pip install -r requirements.txt
python reproduce.py --verify-results
python reproduce.py --demo
```

**Check the reported numbers.** The verifier recalculates the comparisons from the [aggregate experimental tables](results/).

**Explore the simulation.** Open `runs/index.html` in your browser. Switch to evenly spaced sampling to see the dip in the opening figure, or select a failed curve to inspect the errors. The simulation uses invented data and runs locally. Its scores are separate from the experimental results.

[Use your own force measurements](docs/reproduce.md#supply-a-force-matrix) · [Notebook](examples/walkthrough.ipynb) · [Study design](docs/methods.md)

## Team

[Rishyanth Reddy](https://github.com/RishyanthReddy) · [Niklas Bielefeld](https://github.com/the-nik0la0s) · [Lea Schärer](https://github.com/leaschaerer) · [Luis Wüthrich](https://github.com/wuethrich-nsf) · [Ken Merola](https://github.com/kenxd20) · [Vanessa Probst](https://github.com/vanprobst05-maker) · [Kasimir Heeb](https://github.com/buur67)

**ML for Microscopy Hackathon 3 · Challenge 1.14**

Our team collected the recordings, tested the models and prepared the demonstration together. Rishyanth developed the reconstruction and compression code. Niklas compared sampling and model performance, Luis tested transfer between frequencies, and Vanessa compared probe travel and reconstruction on silicon and polymer. Thank you to Nanosurf AG in Liestal, Switzerland, for hosting us, providing instrument access and guiding the measurements.

[WaveMode measurement principle, Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12508714/#smll70484-fig-0001)
