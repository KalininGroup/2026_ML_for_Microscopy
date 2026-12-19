# How the 21R evidence was checked

## What was fixed

The split used indices 0–383 for two ridge fits, 384–1,919 for calibration, 1,920–2,943 for assessment and 2,944–3,327 for the separate stress population. The error phase was sampled once per holder in the regular panels. Both precisions reused each holder, and the stress offsets are paired on a second group of holders. Every interval uses its panel denominator. The regular 1 mK panel was primary.

The independent checker followed the source, input and output digests. It checked that the progress log recorded the calibration lock before assessment. It read the frozen coefficients and unsafe-prefix minima. It did not refit the model or regenerate any holder.

## What 1% means

For each calibration history, the score is its smallest value over all unsafe restart ticks. A strict crossing below a cutoff anywhere in that prefix is equivalent to this minimum being below the cutoff. This counts the repeated opportunities for early release. Each physical fallback must itself be valid.

The checker sorted each of eight columns of 1,536 calibration minima and evaluated the binomial lower tail with log probabilities. For the seventh smallest minimum, eight times the probability of at most six successes under Binomial(1536, 0.01) is 0.04708. At the eighth minimum the corresponding value is 0.11402. Hence the seventh is the highest admissible rank. All eight columns had exactly six smaller scores and one tie. The calibrated thermal cutoffs were 1.05734 nm and 1.06031 nm. These allow earlier starts than the strict 1 nm physical bound while leaving the actual error criterion at 1 nm.

This is a simultaneous confidence statement about the calibration procedure under independent draws from the same population. It needs no independence between the eight columns. The assessment upper limits instead invert a binomial tail separately for each method. Their 95% confidence level is pointwise. Transfer involves a different population with fixed balanced groups at extreme clock rates and mechanical loads. Its counts are descriptive, and the transfer veto uses the observed fraction in each condition. No panel is a hardware guarantee.

## What was reconstructed

- For each of 17,920 decisions the checker inspected the minimum score before release and the value at release against the frozen cutoff and shared fallback. It independently rebuilt the 40-node thermal network, integrated the heater ramps by parts and checked decay of the squared XYZ norm. The signed derivative check places the worst exposure at the first pixel, 96.0041015625 s after restart. The independently computed boundary between the last unsafe and first safe tick agreed throughout. The largest peak discrepancy was below 1.45 × 10⁻¹³ nm.
- A second check reconstructed the thermometer lag state during heating and used a geometric sum for cooling at the archived decision ticks. Across 10,752 empirical score checks the largest discrepancy was below 2.02 × 10⁻¹³ nm for ridge, 1.39 × 10⁻¹³ nm for the cooling-rate method and 1.17 × 10⁻¹⁵ K for the northeast reading. No score changed sides of a cutoff. Earlier prefix minima and the physical bound itself were checked as archived, without rerunning the controllers.
- Every attempt costs its heating duration, the actual wait capped at 1,800 s and the full 256 s repeat slot. Valid first repeats per hour use the ratio of total successes to total time. The primary ridge bill was 954,177 s versus 954,386 s for calibrated thermal, each with 1,022 valid repeats. Heating and repeat slots accounted for 660,021 s in both bills. The bill excludes model setup, commissioning, data collection for calibration, retry sequences and hardware latency.
- The audit replayed the registered 10,000 whole-holder bootstrap weights per panel and independently reselected the fastest and highest-throughput rival on each draw. It reproduced all 24 comparison rows. The 95% percentile intervals describe paired operating differences. They do not establish simultaneous coverage of every comparison.

The source files retain the original audit resource and time guards. The signed inputs, controller code and study artifacts reside separately in the study archive.
