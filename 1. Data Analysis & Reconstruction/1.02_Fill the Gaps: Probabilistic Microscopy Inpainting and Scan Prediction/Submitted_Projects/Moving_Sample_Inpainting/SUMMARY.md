# Fill the Gaps on a moving sample

**Challenge 1.2, ML for Microscopy Hackathon 3.** Scanning ion conductance
microscopy images living cells one line at a time: a frame takes minutes, and the cell
keeps moving while the tip works down the field. Skipping lines buys speed; the price
is the lines you did not measure.

**Headline, with its boundaries.** On two held-out sessions the RMSE on unmeasured
pixels is 15 % below the best of five training-free baselines taken per condition,
over 59,959,415 scored missing pixels, winning 14 of the 18 conditions (six damage
types at three missing fractions). No learned inpainting method was run here, so
this is not a comparison against the published state of the art. The conformal intervals are calibrated to 2.7 points on average and
break where the cell actually moved: on the tenth of pixels that changed most,
the 90 % interval holds 76.9 %. The held-out sessions were also not touched
exactly once: a line-choice script was smoke-tested on four of them during
debugging, so the ordering of the six line-choice strategies was seen before the
final run, with no parameter, threshold or method changed as a result
(`README.md` has the full account).

## The idea

A sparse scan of a moving sample is a filtering problem, so we solved it as one:
predict the surface, measure a few lines, update, and report how wide the
remaining uncertainty is. There is no training and no network.

1. **Predict.** Fit a gain and an offset taking the previous frame to the
   current one, by least squares on the measured pixels only. The fit absorbs
   the per-frame contrast stretch of the export, so no absolute height is needed.
2. **Update.** On measured pixels the innovation is `cur - prior`. Spread it
   into the gaps by coarse-to-fine normalised convolution, so each gap takes the
   finest innovation scale with measured support nearby. Measured pixels are
   returned untouched, so the reconstruction never contradicts the scan.
3. **Gate.** Replay the same mask on the previous frame pair and score three
   routes on the pixels it hides, whose values are known because frame t−1 was
   already scanned: the full filter, the prior alone, and a purely spatial
   reconstruction (biharmonic). The best convex combination is applied to frame
   t; nothing from frame t enters this choice.
4. **Say how sure.** A per-pixel σ, log-linear in distance to the nearest measured
   pixel, recent sample motion and local roughness. Split-conformal quantiles of
   |error|/σ turn σ into intervals.

Development sessions (2020-06-04 to 06-11, 204 triplets) chose the method, fitted
σ and set the quantiles; held-out sessions (06-16 and 06-17, 37 triplets) were
scored afterwards. Consecutive frames correlate at r 0.979–0.992, so a random
frame split would leak.

## What the held-out data says

Each table cell below (never a biological cell) is one damage type at one missing
fraction, 111 frames: 37 triplets × 3 mask draws, 59,959,415 missing pixels in
total. Error is RMSE on the missing pixels over the frame's own standard
deviation. "Best
baseline" is the strongest of five training-free methods, chosen per table cell:
linear row interpolation, biharmonic inpainting, an affine-matched previous
frame, our own spatial filler, and a GP over scan lines whose kernel was tuned
on development data.

| Mask | 25 % missing | 50 % | 75 % | better than best baseline |
|---|---|---|---|---|
| regularly skipped lines | **0.070** | **0.064** | **0.070** | +30.3 % |
| dropped pixels | **0.049** | **0.056** | **0.062** | +24.6 % |
| randomly skipped lines | **0.060** | **0.065** | **0.079** | +21.9 % |
| small holes | **0.071** | **0.078** | **0.090** | +9.9 % |
| scan stopped early | 0.081 | **0.155** | 0.193 | +2.2 % |
| one large region | **0.194** | 0.235 | 0.245 | +1.4 % |

At half the lines skipped: PSNR 47.4 dB, SSIM 0.996, Pearson r 0.997 on pixels
never measured. On line and pixel
masks the filled texture matches the truth: on the official script's sharpness
measure, gradient magnitude inside the gaps correlates with the truth at 0.92–0.95
against 0.53–0.69 for biharmonic inpainting, and the Wasserstein distance between
true and reconstructed height distributions is 0.0030 against 0.0449 for scans that
stopped early.

**A seventh mask, added last and scored once.** With everything above frozen we
added the challenge's "pixel runs", 20 consecutive missing pixels along the scan
direction: 0.057, 0.061 and 0.071 at 25, 50 and 75 % missing, against 0.059, 0.066
and 0.075 for biharmonic and 0.060, 0.069 and 0.107 for row interpolation, 111
frames a table cell, the 90 % interval holding 94.3–94.9 % on a pattern the σ model
never saw.

**Where it loses.** On 4 of the 18 table cells the plain affine previous frame is
better, by 0.3 % to 4.9 %, all four large contiguous gaps: one large region at 50 %
and 75 % missing, a scan stopped early at 25 % and 75 %. The gate narrows that loss
without closing it.

**Intervals.** Split conformal assumes calibration and test pixels are exchangeable,
which a structured mask over a moving cell does not deliver, so coverage here is
measured on this mask family rather than guaranteed: the quantiles come from one
development session, the test pixels from two later ones, and the masks are line and
hole patterns, not random pixels. On 2,664,000 held-out missing
pixels the intervals hold 52.0, 83.8, 93.2 and 97.0 % at the 50, 80, 90 and 95 %
levels, a mean absolute calibration error of 2.7 points, and no mask type is worse
than 6.5 points, and predicted σ correlates with realised absolute error at 0.48.
Above the development set's 90th percentile of predicted motion, a threshold a
microscopist can apply before measuring, the 90 % interval still holds 93.0 %, and
a separate quantile per predicted-motion bin brings the mean error on that stratum
from 7.3 to 4.1 points. That threshold selects 20,247 pixels here, 0.8 % of the
held-out total, because these sessions moved less than the development ones.

## Three things that did not work

**Choosing lines by where the cell moved barely beats spacing them evenly.**
Lines for frame t were chosen from frames t−1 and t−2 only. Spacing them at equal
quantiles of a motion-weighted density beat even spacing at every budget on
development data, by 3.4 % to 14.8 %; on held-out data that gain survived only at
20 lines of 200, where it was 7.5 %, and even spacing won by 4 to 7 % at larger
budgets. An oracle allowed to see the true frame did no better at 20 and 33 % of
lines. The signal is real: the top tenth of rows by past motion carries 20.8 % of
the next interval's movement against 10 % by chance, and row-wise motion persists
at r 0.86. Error grows faster with the largest gap than it falls with lines spent on
busy rows.

**The intervals are not honest where the cell actually moved.** On the tenth of
pixels that changed most between frames the 90 % interval holds 76.9 %, a mean
calibration error of 15.4 points. Two conditional schemes, with bins and quantiles
from development data only, did not help here: Mondrian conformal by σ decile
(15.9 points) and by predicted-motion decile (15.3 points). This stratum is
selected on the realised innovation, the part of the motion that nothing seen
beforehand predicts, so no interval calibrated on pre-measurement information can
cover it. A microscopist can be told where the intervals will be wide; a cell that
starts moving mid-frame will still break them.

**Our spatial filler is not the best spatial method.** On the 126 TIFF frames, which
carry no timestamps and share no content with the sequences, biharmonic inpainting
beats it on small holes (0.140 against 0.190 at 25 % missing) and ties on skipped
lines. The advantage above comes from time, not from the smoother.

**Controls.** Eleven controls ran on planted surfaces before any real frame was
touched, each watched to fail on a deliberate break
(`results/controls.json`). Two caught real faults: a biased first gate, which put a
prior weight of 0.90 on a plant where the temporal route was 6.5 % worse, and a
reader that skipped its scaling on 16-bit PNGs. The metric code agrees with
scikit-image exactly on SSIM and to 1.4 × 10⁻⁹ on PSNR over 8 trials.

**Limits.** The data are SICM only, so the STEM half of the challenge, and any
lattice-preservation claim, is not addressed. The method assumes the two previous
frames were fully measured, matching a reference scan followed by sparse scans
rather than a fully sequential sparse acquisition. Pixel runs sit outside the
headline average, since they came after the σ model was fitted. Every frame carries
its own contrast stretch, so all errors are in units of the per-frame range and no
nanometre figure is claimed. The held-out benchmark was run twice, before and after
the GP baseline's kernel was tuned on development data, which made the comparison
harder for us rather than easier; the numbers above come from the second run.

**Data.** Ayar, Penedo, Shi, Drake and Fantner, *SICM images dataset*, Zenodo record
24306933, 2025-10-13, **CC BY-SA 4.0** (verified on the record). Nearest prior
work on the same data, verified against CrossRef: Ayar et al., "Deep-Learning-Assisted
SICM for Enhanced Real-Time Imaging of Nanoscale Biological Dynamics", *Small Methods*
**9**(12), 2025, doi 10.1002/smtd.202501080: a partial-convolution network for the
same task, abstract read only. Code MIT.
