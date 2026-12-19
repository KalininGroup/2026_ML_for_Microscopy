# Can any individual library material plausibly generate a measured scan?

17 December 2026, after all sealed predictions and the real-map and mismatch-ladder diagnostics. An exploratory model check motivated by the high recorded losses of the real scans. This test is specific to the stipulated simulator and instrument priors. It does not test the measured twist angle, reject graphene physics, or produce a probability of correctness for a fitted label.

## Reasoning and fixed decisions

For a panel X and a fixed template t, define D(t,X) to be the minimum mean loss across the same finite 405,756 nuisance configurations used to fit that material. The seven-node measurement quadrature, broadband transmission and noise belong to the simulator, and the profiled inversion remains simplified. For each of the 86 original materials independently, simulate B = 255 new panels and record the 255 losses at that material, retaining clipped cases. There is no optimisation over template identity in this step. If X were another draw from this material and nuisance law, its rank would be exchangeable with the 255 simulations. The one-sided upper-tail diagnostic is

    p(t) = (1 + number of simulated D(t) >= observed D(t)) / (B + 1).

Include ties. For a finite composite null of any material, use the largest p(t) across the 86, since that is at least as large as the rank p of the true generating material. No mixing prior over templates is required. Report the compatible set at 0.05 (retain p > 0.05) and a stricter rejection rule at 0.05/4 per scan. Report each panel separately. Also take the larger of the two simulator maxima as a union check. A max over alternatives is conservative for an unknown generating law drawn from this finite list. These calculations are marginal over the stated nuisance distribution, with no validity claim at arbitrary fixed instrument settings or under model mismatch. Adaptation to prior data limits interpretation of this post hoc check.

## Simulators

Use the real selection in chreal.realfit. The lock-in and temperature kernels are fixed from each scan. At the selected gate columns extend the chosen bias axis downwards by 0.25 mV sampling to the negative setpoint, as in the paired device check. Use −100 mV and −1 nA for both Wong scans and −80 mV with −0.8 nA or −1.8 nA for the Oh scans. Compute measured-current scaling and noise before subsetting to the original bias grid.
* M. The previously used medium nuisance distribution from robust/worlds.py, native nearest filling with the public seven-node quadrature.
* S. Same distribution of calibrations, smear, widths, transmission, glitch rates and disorder, with continuous linear interpolation in filling before quadrature. Multiply the white, floor, pink noise and column jitter scales by two. This tests a broader departure from the fitted operator. It combines two changes.

Pair M and S within a simulation by sharing all random draws before scaling. The seed 729113 derives independent sequences by panel, template and repetition block for production. Design and parity tests use 729112. Preserve the deterministic block size used to generate draws. Preserve every material, including those with missing filling rows. Show extrema of the simulated losses and count clipping. For every material log the maximum score, rank and input fingerprint. Save all simulated loss values for inspection, without data files or maps.

## Implementation and diagnostic controls

To economise, use the equivalent linearity of energy convolution and the seven-point average. Batched GPU implementation with the same noise law, including pink noise generated from independent uniform phases. Require pilot checks of the clean intensity, noisy rendering and profiled score with literal CPU/reference computations for both laws and each panel, and parity on all GPUs. Require map relative L2 error below 2e−6 and loss absolute discrepancies below 1e−5. Use a conservative score slack of 1e−5 for production, counting any simulation within this distance as exceeding the observed loss. Raw ranks as a sensitivity. Use a direct CPU fallback if necessary. Check the real losses against the original double precision search for every template.

For a positive control use the held-out unaltered and shifted spectra in robust/TRANSFER.md (including their original setpoint convention). Report compatible set sizes, true-template retention and empty-set rates on their own nominal and perturbed cases for both measured geometries. Use the same thresholds as above. Treat transfer to spectra between library points (robust/NOVEL.md) separately, where no template is true. These are descriptive controls because the generating pipeline differs, and none enters the thresholds or the estimates. An empty set is actionable evidence of disagreement with the specified simulation, not an instruction to select the least-bad value with narrower uncertainty.
