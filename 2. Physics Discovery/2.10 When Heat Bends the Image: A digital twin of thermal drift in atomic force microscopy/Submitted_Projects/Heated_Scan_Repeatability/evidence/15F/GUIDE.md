# Fixed-clock controller handoff

Stage these seven Python files and `ops.json` over a fresh copy of the 13D scientific sources, priors and schedules. Retain the existing supervision template with identity `remedy15`, 790 CPU seconds, the same 25-minute wall guard and `check_ops.py` preflight. Use a fresh parent-owned grant only. There is no launch command in this folder. The lead reported that the staged deterministic preflight succeeded on the numerical files present at 16:52 Denver. Include [PROTOCOL.md](PROTOCOL.md) in the complete stage seal before a draw.

## Mechanism

The controller [remedy15.py](methods/remedy15.py) has the same released-prefix signature as `hybrid.update`. It keeps the 500 signed bend and creep histories and the existing joint XYZ and slope covariance including shared survey, plane and detector cross-terms. Write the observation vector as a thermal prediction plus a potential marker error and detector noise. For each motion component add covariance only to the measured Z levels and their time contrasts. Reweight each thermal history using the full Gaussian likelihood including its log determinant. Average the conditional **stage** predictions. Never add estimated marker movement to the command.

Prior mass 0.50 uses the old hybrid's quiet, reversing-rate and independent-rate mixture. Give 0.25 each to accumulated and bounded returning movement. Their common onset is uniform over the public interval 96–264 s. Use six Gauss–Legendre points per unobserved gap and two per observed support. Onsets later than the last released support contribute exactly to the quiet component. There are 19 components at the first question and 35 at the second.

For ages x and y in seconds after an onset, clipped to zero before it, let m and M be their minimum and maximum. An uncertain initial speed with SD 0.10 nm/s and Brownian velocity increments with variance q = 0.02²/60 per second give displacement covariance

    K(x,y) = 0.10² xy + q m²(3M − m)/6.

The second kernel models a smooth trajectory minus its initial value. For k(x) = 0.60² exp(−x²/(2 × 6²)), use k(x−y) − k(x) − k(y) + k(0). This permits bounded excursions without supplying their true sign or period. Both kernels are projected onto the current fitted center times and the actual signed rate weights on the interpolation grid. This is a linearized observation model. The speed prior and process scales are fixed hypotheses, not measured hardware parameters.

The uncoupled control removes the added Z-to-rate covariance while retaining the separate level and rate blocks. The broad-error control independently allows a 25% chance per post-warm visit of additional uncorrelated height SD 4 nm and rate SD 0.10 nm/s on top of the historical mixture. XY-only keeps the warm XYZ and rate and exactly marginalizes out subsequent Z levels and rates. All comparisons pay for the same acquired patches.

## Verification

[check_math15.py](methods/check_math15.py) uses only handwritten arrays. It compared the optimized estimator to explicit Cholesky likelihoods for every motion component and 500 signed histories. It passed sign reversal, PSD, legacy parity, identical ablation marginals, XY invariance and rejection of unreleased or invalid contrasts. The final local arithmetic check used 0.0283 CPU s after imports. This is not an empirical forecast result.

The main files are `decision.json`, `contrasts.csv`, `advisory.csv`, `safety.csv`, `pairs.csv`, `proxy.csv`, `forecasts.csv`, `alarms.csv`, `announcement.csv` and `metrics.npz`. The 230,400 forecasts are paired across just 320 independent holders. Check the primary result against all 30 controls, the quiet reversals and the half-speed result before reporting narrower findings. A positive component comparison alone cannot replace the prespecified gate. See [the 13D diagnosis](DIAGNOSIS.md).
