# Initial source audit, before replacement

The working copies came from the verified portable review kit and its recommended raster. I read the prior portable report, its group 2 JSON, previous session/observer scripts, the pinned skill_factory README and example focus skill, and mlm3/skills.py. No historical validation records were reopened. The reproducer uses the same task-major order, one twin per group. The height check on 6 follows focus 4–6 and heights 4 and 5. There are no intervening vision tasks.

## Height

original/eucentric_height.py register applies a Hann taper to a high-pass residual of images pre-smoothed at 1.5 pixels. It whitens the cross spectrum of B with conjugate A, flooring magnitudes at 0.0001 of maximum. The strongest cyclic peak gets independent three-sample parabolic offsets. Its global z-score includes the peak, unlike a sidelobe statistic. choose rejects confidence below 12, invalid span or pitch, degenerate direction, and motion above 115 µm. A 200000 nm sentinel is indistinguishable to run from an excessive correction. Its 230 nm deadband suppresses small moves. Displacement length uses the sign of the column alone. Near zero, transverse drift inflates the length and a small column perturbation can reverse the inferred sign. Blank, non-finite and repeated input checks are incomplete.

For each ±0.004, ±0.018, ±0.035 rad pair the code uses the measured sine difference. It accepts later low confidence after a correction, yet aborts on the very first rejected pair without trying another separation. A wide pair without a coarse estimate risks losing overlap for large errors. Z is updated relative to readout. Tilt, brightness and magnification are restored, but the forced zero defocus leaks on every exit and there is no Z rollback after an acquisition failure. The registration experiment must distinguish peak quality, geometric plausibility and overly large inferred motion.

## Aperture

original/center_c2_aperture.py uses vendor aperture and beam centering, then thresholds a 512-square fluorescent-screen image at 48% of its high percentile. A constant intensity approach direction attempts to suppress hysteresis. The area and radial clipping tests discard partial discs. Pairwise slopes over intensity differences greater than 0.016 are combined by coordinate medians. The fixed 1600, −1200 offsets and signed 348 gains are profile calibrations, not universal optical constants. Ten samples per pass and up to three iterations can be expensive. One slope suffices even though it provides no redundancy. The final update may be returned without demonstrating convergence. A clipping retry recentres at another magnification. On exceptions aperture position is reset, but the vendor beam-shift side effect is not explicitly reversed. No vendor autofocus is used. Test a shorter sweep with robust slopes and check restoration.

## Focus

original/tem_autofocus.py minimizes coefficient of variation on the inner 384-square crop. Seven 1000 nm-spaced points bracket a coarse minimum, then four offsets each at 300 and 80 nm refine it. Only when ±80 neighbours are present is quadratic interpolation used. Duplicate offsets and invalid contrast are rejected. The denominator test admits either sign and the planner does not require positive evidence of curvature on a flat nonblank curve. A final bound of ±3800 nm constrains the offset. Failure restores defocus and brightness. Candidate budgets should preserve the endpoint reach, check positive curvature, avoid duplicate samples and measure worst-case accuracy, not just mean contrast.

## State

The pinned _base moves XY and tilt and sets magnification, without resetting Z. The pinned twin engine/core.py randomize replaces hidden alignment parameters and resets drift and hysteresis but keeps stage Z. Thus seed 6 starts at a different physical error after 5 than in a fresh session. The evaluator calls check even after exceptions. Raw and clean passes must be separated. It rounds seconds to tenths before averaging. The four published thresholds used here are strict 0.5 µm, 0.01 and 50 nm for controls and inclusive 15% count error. Particle F1 is inclusive at 0.6.
