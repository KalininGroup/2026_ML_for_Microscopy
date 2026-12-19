# Does a Gaussian filter change the simulated Ti-shift gain?

16 December 2026 · Same Sites 47336ee · Private · An addition to the archived record

The challenge lead suggested first checking whether the under-read exists in the unenhanced, noiseless simulation. The [thermal study](../physics-118/README.md) already shows it does. This folder adds the next step: the same saved renders, read with and without a Gaussian filter. The [protocol](PROTOCOL.md) was [hashed](protocol.lock.json) before any filtered gain was computed. No new simulation was run.

**Result.** By the registered rule, at the width matched to the experimental frames, the three valid planes give one "no material change" (3.1 nm) and two inconclusive (6.2 and 18.7 nm). The filter lowers the Ti-only gain by 0.013 to 0.022 across all eight thicknesses. That is small beside the under-read already present without it, which is 0.22 at 3.1 nm and 0.30 to 0.39 beyond. The bias belongs to the mixed Ti–O column. Filtering adds a little to it.

## The bias before any enhancement

Noiseless images, no filter, frozen phonons, ±10 pm shift. Gain is recovered over imposed shift.

| Thickness (nm) | 3.1 | 6.2 | 9.4 | 12.5 | 15.6 | 18.7 | 21.9 | 25.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ti only | 0.779 | 0.614 | 0.664 | 0.705 | 0.697 | 0.673 | 0.676 | 0.689 |
| O only | 0.223 | 0.392 | 0.345 | 0.306 | 0.300 | 0.326 | 0.319 | 0.303 |
| Ti and O together | 1.002 | 1.007 | 1.009 | 1.011 | 0.997 | 0.999 | 0.994 | 0.992 |

The image peak follows the whole column. It reads the projected Ti position only when the oxygen moves with it.

## With the Gaussian filter

The filter is applied to the periodic tile before resampling and before the image is divided by its maximum. Widths are set against column spacing: on the ten experimental frames σ = 1 px is 0.0788 of the median nearest spacing, which is 21.76 pm for the 276.1 pm Sr to Ti–O spacing.

Change in Ti-only gain, filtered minus unfiltered, four blocks, 95% interval:

| Thickness (nm) | 3.1 | 6.2 | 9.4 | 12.5 | 15.6 | 18.7 | 21.9 | 25.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| σ = 15.6 pm, one pixel | −0.009 | −0.009 | −0.014 | −0.012 | −0.010 | −0.011 | −0.011 | −0.009 |
| **σ = 21.8 pm, matched** | −0.014 | −0.013 | −0.022 | −0.018 | −0.017 | −0.018 | −0.018 | −0.015 |
| lower | −0.017 | −0.023 | −0.029 | −0.024 | −0.021 | −0.022 | −0.023 | −0.019 |
| upper | −0.010 | −0.004 | −0.015 | −0.013 | −0.012 | −0.014 | −0.013 | −0.011 |
| σ = 43.5 pm, double (control failed) | −0.015 | −0.009 | −0.026 | −0.020 | −0.018 | −0.024 | −0.026 | −0.018 |

## The registered rule

A change needs an interval that excludes 0 and a difference of at least 0.02. No material change needs the whole interval inside ±0.02.

At the primary width and the three planes that passed every gate:

| Plane | Difference | Verdict |
|---|---|---|
| 3.1 nm | −0.014 [−0.017, −0.010] | no material change |
| 6.2 nm | −0.013 [−0.023, −0.004] | inconclusive |
| 18.7 nm | −0.018 [−0.022, −0.014] | inconclusive |

Across all eight planes the primary width gives two "no material change", one "changes" (9.4 nm, −0.022) and five inconclusive. Every interval lies below zero, so the direction is consistent: the filter lowers the read. The size sits at the 0.02 margin, which is why the rule cannot separate the two verdicts at most planes. At one pixel all eight planes are "no material change".

## Controls

- All 16 sites were found in every readout.
- The null scene stays below the unfiltered noise floor at every width and thickness.
- At one pixel and at the matched width, the joint pair stays within 0.007 of its unfiltered gain.
- **At double width the joint control fails.** The whole-column gain rises by 0.021 to 0.057, so the readout itself is no longer faithful there and the Ti-only numbers at that width should not be interpreted.

At the matched width the other Ti pairs move the same way: ±5 pm by −0.013 to −0.023 and ±20 pm by −0.012 to −0.019. The O-only gain rises by about the amount the Ti-only gain falls, +0.014 to +0.029, and the opposed pair falls by about twice that. The static slab moves more at one plane, −0.031 at 6.2 nm, with no interval since it is a single render. Every pair, width and thickness is in [results.json](results.json).

With no filter this code returns the saved static gains and the saved joint blocks exactly, and the block means of every pair match `physics-118/calibration.json` to within 10⁻¹². The protocol asked for an exact match with the saved four-configuration gains. The saved per-block file holds the joint pair only, so the other pairs were checked against the calibration means.

## Reporting spacing error with the fraction measurable

The challenge lead asked that spacing error always appear beside the fraction of reference spacings still measurable, and that results on experimental images be called agreement with fitted references. For the ten experimental frames, from the [denoiser study](../denoisers-118/README.md):

| Arm | Reference spacings measurable | Agreement with fitted references (px) |
|---|---:|---:|
| Raw | 482 of 514, 93.8% | 0.372 |
| Gaussian, as the starter ships it | 455 of 514, 88.5% | 0.222 |
| Gaussian, filtered before scaling | 474 of 514, 92.2% | 0.222 |
| Median 3×3 | 471 of 514, 91.6% | 0.268 |
| Wiener 5×5 | 475 of 514, 92.4% | 0.382 |

The agreement column is the mean absolute spacing difference on the 442 spacings measurable in every arm. These are fitted references. The numbers say how closely each arm agrees with them. They do not measure absolute accuracy. The archived README uses the word error for the same quantity and is unchanged.

On the 404 synthetic parents the coordinates are known, so error is the right word there: raw measures 182,518 of 212,064 spacings (86.1%) at 0.611 px, and the filtered-first Gaussian 188,323 (88.8%) at 0.364 px. On Wei, raw measures 12,378 of 27,804 (44.5%) and the Gaussian 17,945 (64.5%).

## Limits

- Noiseless images. This shows what the filter does to the read. It does not show what filtering does to a noisy image, where it may help by steadying the fit.
- The simulated readout is the Gaussian fit. The experimental frames used the starter finder. The two parts of this page do not carry across.
- The matched width assumes the ratio of σ to column spacing carries over from the experimental specimens, which are a different material.
- Holding oxygen fixed while Ti moves is a controlled test. It is not a relaxed distortion.
- One material, one set of optics, four configurations per block, simulation only.

## Run

```
python -E -B smooth118.py   # checks the saved gains, then computes
python -E -B verify.py      # hashes and byte-for-byte reproduction
```

NumPy and SciPy only, on CPU. Nothing in `physics-118` is written.
