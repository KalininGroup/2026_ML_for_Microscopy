# Can an error radius travel to a new acquisition?

[Inspect the blocks and methods](Results.html) · [Scoring table](zhang/scores.csv) · [Reference checks](zhang/blocks.csv) · [Research sources](Sources.md)

**The radius failed a new acquisition test.** On a separate SrTiO₃ scan series from [Zhang et al.](https://doi.org/10.18126/1H93-N56I), the original nominal 90% radius covered 69.8% of linked measurements against reference A and 70.4% against B. Those are equally weighted means of 20 consecutive blocks. They come from one acquisition. A measured discrepancy against a fitted reference includes error in the reference itself.

## An independent acquisition with limited reference precision

The instrument metadata associate S2_2 with the HAADF detector. The 500 frames have 256 × 256 pixels at 21.76376 pm per pixel. The existing model supports two other pixel spacings. We resampled on a centered 352 × 352 grid at 15.625 pm with cubic interpolation. This changes noise correlation. The study tests this explicit adaptation. Native-scale transfer remains unknown.

Each block has five test frames and two disjoint ten-frame reference sets. The reference sets share a registration coordinate system. We saved all 200 prediction records for the two detectors before fitting the references. No S2 outcomes were used to set calibration factors. Each detector was fixed across original and Gaussian-smoothed versions of the resampled frame.

Only **3 of 20** blocks passed the adapted checks. We required 16. The median block's 90th percentile disagreement between references was 5.89 pm. Seventeen blocks breached 5 pm. Block 0 also had a 177 px alignment step. The previous 384 px area criterion was impossible at this field size. We disclosed that failure in advance and used a separate 224 px diagnostic bound. Dropping block 0 after scoring changes coverage on A from 69.8% to 69.9%. No choice of subset rescues a physical accuracy claim.

| Bound from earlier data | Mean radius | A coverage | A loss | B coverage | B loss |
|---|---:|---:|---:|---:|---:|
| Original learned bound | 16.09 pm | 69.8% | 1.657 | 70.4% | 1.625 |
| Rescaled learned bound | 25.58 pm | 94.0% | 1.486 | 94.2% | 1.492 |
| Constant empirical bound | 14.45 pm | 73.6% | 2.980 | 74.2% | 2.932 |
| Moment estimate | 14.45 pm | 73.6% | 2.979 | 74.2% | 2.932 |
| Scaled local fit uncertainty | 13.44 pm | 66.6% | 3.269 | 67.4% | 3.214 |
| Vector length plus offset | 14.76 pm | 61.5% | 1.425 | 62.8% | 1.336 |

Widths shown are for A. Loss is the 0.9 quantile loss in pm. A miss costs nine times as much as the same amount of overestimation. The lowest loss did not meet coverage. Rescaling the original bound improved coverage at the cost of much wider radii. Counting unlinked measurements as misses gave 87.9% for that rescaled bound on A. The failed reference gate prevents promotion of any candidate. See the [pre-scoring protocol](External.md), [scale factors](zhang/scales.json) and [failure sensitivity](stem-audit.log).

On A, 18,025 of 19,130 reference queries had linked U-Net predictions. Of these, 17,290 matched all five site identities. The count meeting both the 10 pm criterion and exact identity rose from 7,411 before smoothing to 8,533 after it. The starter changed from 556 to 379. The count uses every reference query in the denominator. The radius table uses linked queries and can include wrong identities. These are different questions. [Counts by detector](zhang/retention.csv).

## Why we investigated noise and reference choice

On the earlier [Vasudevan and Duscher acquisition](https://zenodo.org/records/8190744), 488 of 501 five-site units had usable Gaussian fits in all 25 frames. A local residual model propagated position variance with weight one at the center and 1/16 at each corner. It predicted 3.92 pm vector RMS. The observed temporal RMS was **7.86 pm**. A fit that assumes independent residuals and independent sites missed half the observed scatter. This alone cannot distinguish scan noise, correlated pixels, model mismatch and actual motion.

The relative spread of per-cell variance was 0.222 versus 0.204 under a homogeneous independent Gaussian model. Adjacent series of 12 frames disagreed by 5.50 pm at the 90th percentile on average, versus 5.10 pm for alternating frames. Those windows overlap. A fitted additive floor accounted for 24.6% of the ten-frame adjacent prediction, just short of the 25% flag. For alternating frames it was 2.0%. The contrast is consistent with time dependence. No constant bias can be identified this way.

The vector length was hard to beat on the first scan. For detector vector v and reference r, the difference between ||v − r|| and ||v|| in absolute value cannot exceed ||r||. Near zero, simply predicting ||v|| has an advantage. The earlier prediction errors on A were 1.92 pm for length, 2.79 pm for an estimate using eight neighboring cells with no shared detector sites and 4.07 pm for the trained forecast. A within-stack correction to vector length covered about 90% there. On S2 that frozen rule covered only 61.5%. The earlier apparent calibration did not transfer. The earlier comparisons reuse cells and references. [Noise protocol](STEM.md) · [Per-frame calibration](noise/calibration.csv) · [Point forecasts](noise/point.csv).

## Controlled shifts in three further fields

We also tested three [PARADIM HAADF images](https://data.paradim.org/doi/mjbn-ym63/) from figures 2, 3 and 5. These are registered single images without confirmed physical calibration. We imposed a half-pixel translation on 160 local windows per image. Gaussian refitting recovered 466 of 480 shifts within 0.2 px. The smoothed starter recovered 283 and the raw starter 61. Unavailable predictions count as failures. The advantage held on all three fields. This is an image translation test on preselected peaks. Cubic interpolation and shared pixels make the pair strongly correlated. No atomic motion or five-site recovery was measured. [Shift protocol](Motion.md) · [Results](independent/sensitivity.csv).

## Reproduce

Run `python -I -B check_stem.py` here for a standard-library audit of every score, missingness calculation and shift table. It cannot certify the references. Full instructions are in [Reproduce.md](Reproduce.md).

The investigators have no independent physical position labels for these fields. Before using these radii for acceptance, test multiple independently prepared specimens with nonzero displacements, instrument calibration and a separately verified reference that meets the precision threshold.
