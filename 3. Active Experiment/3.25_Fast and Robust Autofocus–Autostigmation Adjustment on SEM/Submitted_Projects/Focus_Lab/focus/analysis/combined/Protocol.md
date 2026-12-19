# Can separate fixes survive a single image budget?

This is a private reanalysis of the same 40 SEM-FASTGym volumes. Volumes 14 and 35 motivated the interventions. We have no independent recording session or verified specimen map. Seven acquisition dates give seven groups for the sensitivity analysis. Starts and training seeds within a volume are repeated observations.

## Primary decision

Use the original 25,346 starts, date-excluded weights with seeds 325, 326 and 327 and 25 requests. Give one vote to each volume after averaging its starts and seeds. A success is an explicit stop exactly at the operator setting. Count a strict success only if every acquired image came from the recorded volume. A movement changes one parameter by one or two grid units. Charge every return, repeat, exit attempt and initial frame. STOP is free. Keep the two-cell simulated margin and the frozen model weights. Pass the controller only image features, relative actions and budget.

Compare the focus-then-return combination against late escape, directed focus alone and the strongest earlier practical alternative, multiscale return alone. The goal is a rule that helps on other volumes even if the two known failures are removed. Promotion requires all of the following.

* At least 0.5 percentage point higher exact rate than late escape, and a positive gain over each individual component.
* Improved exact rate on at least four of seven dates against late escape, positive mean gain after excluding volumes 14 and 35 together, and no sign reversal after removing any single date.
* Higher strict success, no increase in mean exit rate, at most 0.1 percentage point of starts spoiled, and at most one extra mean request against late escape.
* On the paired perturbation sample, no fall in average exact stops versus late escape at either noise level. No qualifying rule can establish external validity on reused data. Treat differences below 1e-12 as ties.

## Competing policies

Preserve the current neural correction, refinement and late escape. For the directed probe require measured declines on both sides of focus and at least threefold asymmetry. If the unseen position two units toward the shallower decline costs an affordable round trip, measure it. Keep it only when both scores improve. A successful late trip bypasses this probe.

The return rule chooses the best acquired multiscale score and moves back if it strictly improves the current score and the return fits. Break tied maxima by first occurrence. A probe that failed the two-score test remains in history. Record whether a subsequent return undoes that rejection. Compare the combination with giving an affordable return priority over the probe, and with requiring three of four scale-specific gradient energies to agree before a return. Secondary arms cannot replace a failed primary.

## Transfer and stress checks

Run the five upstream volume folds with all three seeds. Separately exclude both date and magnification on the 33 volumes with known magnification using seed 325. Repeat the date comparison at 50 requests with seed 325.

Before scoring, fix 16 starts per volume without replacement (seed 32801 plus volume index). For date weights 325 at 25 requests replay those 640 starts from images without added noise and with two independent draws at each of two noise levels. Add zero-mean Gaussian noise of standard deviation 2 or 8 grayscale levels to the recorded or simulated 8-bit image, clip and round. Use the same random field across policies at each acquisition index and scale it between noise levels. Use a fresh field on a repeated visit. Recompute the 19 features. These are uncalibrated stress tests and do not simulate measured instrument noise. No loss of precision or wall-clock speed claim follows from them.

Reconstruct every trajectory and verify all shared paths against the previous study. Verify the return-only arm against the saved per-volume counts. Recheck all unperturbed sample paths against the full runs. Keep exploratory diagnostics separate from the advancement decision.
