# Evaluation protocol

## Measurement and information flow

The core scalar is the right-minus-left mean phase difference in two fixed central rectangles: rows `[H//3:2*H//3]`; right columns `[5*W//8:7*W//8]`; left `[W//8:3*W//8]`. Units are radians. This cancels a constant phase offset without erasing a gradient. The starter error tolerance is **0.03 rad**. Keep regions, aperture and tolerance fixed for baseline comparisons; describe any modified protocol separately.

`Replay.next_pair()` reveals one object frame and one independently noisy reference frame. The baseline estimates from these observed pairs only; truth is accessed by the evaluator after a stopping index has been chosen. The replay is a transparent protocol, not a secure hidden-test server. All variants of one underlying scene, acquisition or specimen stay in one partition. Validation seeds start at 100; evaluation seeds at 10000. Six scenes per split exercise the code, not statistical generalization.

## Reconstruction and uncertainty

The synthetic image model is `I = counts*(1 + visibility*cos(carrier + phase))`, followed by independent Poisson sampling of object and reference holograms. The reference has a common smooth aberration phase and independent shot noise. Image size is 128 × 128; carrier is (0, 28) FFT bins. A fixed radius 8 aperture is flat to radius 4 then cosine tapered. No physical detector transfer, drift, specimen dynamics, beam damage or calibrated dose is simulated.

Reconstruction demodulates the positive sideband, Fourier filters the object and reference identically, forms `angle(object_wave*conj(reference_wave))` and applies simple two-axis unwrapping. Only one constant phase offset is removed. This unwrap assumes a smooth field without residues; difficult cases need a stronger method. There is no automatic registration. Phase retrieval becomes invalid at low fringe signal even when a smooth-looking phase map is returned.

At scheduled looks 4, 8 and 16, scalar measurements from independent pairs are averaged. The interval half-width is `t(1-alpha/(2*L), n-1)*sample_std/sqrt(n)`, with alpha 0.05 and L = 3 planned looks. This Bonferroni correction addresses optional stopping at the scheduled looks under an approximately normal independent measurement model. It does not correct bias, establish Gaussianity, or validate coverage under drift/correlation. Pointwise repeat standard-error images are diagnostic maps, not simultaneous spatial confidence bands. Reusing one reference across objects would correlate errors and invalidate this formula.

The visibility diagnostic is twice the mean recovered sideband amplitude divided by mean hologram intensity, taking the smaller object/reference value and then the median across pairs. The policy rejects visibility below 0.08, accepts if the scalar half-width is at most 0.03 rad, and otherwise requests more. At the final budget an unmet precision criterion is invalid with reason `precision_budget_exhausted`. The decision rule never consults synthetic truth.

## Required reporting

- Phase RMSE in radians after one global gauge offset; never fit/remove a truth-dependent plane.
- Vector-gradient RMSE: square root of the mean of the sum of squared x/y derivative errors, in rad/pixel. The outer 8-pixel border is excluded from map metrics; rectangle measurements use interior regions.
- Absolute scalar measurement error, empirical interval coverage and interval width.
- Accepted fraction, error among accepted cases and wrong accepts (error above tolerance), with both all-case and accepted-case denominators. No accepted cases means null conditional error, not zero.
- Object frames, reference frames and total frames. Charge every acquired frame even when a result is invalid. Equal frame count is only an acquisition-cost proxy.

CSV columns include these quantities and all policy decisions; JSON contains per-policy summaries. `replay_history.json` stores decisions at each scheduled look for inspection. The offline evaluator computes all prefixes for fixed controls as well as a selected stopping prefix; the quality policy's selection uses only the current and earlier look estimates.

Fixed 4-pair and fixed 16-pair controls accept all cases to expose their failures. Compare their full-coverage errors and costs with the quality gate's accepted coverage. If adding random allocation, repeat seeds and match total cost exactly.

## Resolution and physical interpretation

All starter reconstructions use the same aperture. Smoothing can lower variance while changing resolution and bias; report the effective spatial resolution and keep measurement targets identical when comparing methods. Do not use ground truth to tune a test-case mask or phase offset beyond the declared constant gauge. Synthetic truth supplies exact phase; experimental reconstructions supply reproducibility/reference comparisons, not exact truth.

Magnetic field inference requires separating electrostatic and magnetic contributions, accounting for specimen thickness/geometry as needed, and spatial calibration. Report the starter gradient in rad/pixel. Vacuum near a magnetic specimen can contain real stray fields; low vacuum variation alone does not validate a field measurement.
