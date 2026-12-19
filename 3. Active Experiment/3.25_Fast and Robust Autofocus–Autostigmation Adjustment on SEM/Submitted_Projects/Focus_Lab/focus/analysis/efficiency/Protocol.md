# Can we save an image without giving up a correct stop?

The experimental unit for reporting is a recorded volume. Withhold an acquisition date for the main test. The 40 volumes span seven dates. We have used them in previous development work. A held date does not demonstrate a held specimen. Reason about transfer across dates, not independence of starts or training seeds. No instrument measurements or claims of deployment.

## Before scoring

Use every one of the 25,346 starts, date-excluded weights with seeds 325, 326 and 327 and a budget of 25. Average the paired changes within each volume and seed, average the three seeds, then weight volumes equally. Keep only a deliberate stop exactly at the operator setting as success. The primary metric is mean requests saved at constrained accuracy versus the full combined search. Charge the first frame and every intermediate move, revisit, return and attempted exit. Count actual images separately. Use the existing two-cell simulator margin. Move a single axis one or two steps per request. STOP is free.

Test the 0.975 trained vote against the frozen full combined policy. The score is a tree vote, not a calibrated probability. Require all of the following before promoting.

* Save at least one request per start on average. Save requests on at least six dates and outside both volumes 14 and 35. Save at least half a request versus the earlier late-escape reference.
* Lose no more than 0.25 percentage point in exact or strict accuracy against the full combined search. Strict counts any visit outside the recorded area as failure. Spoil at most 0.5 percentage point of all starts. No increased exit rate. No date may lose more than one percentage point.
* Preserve the same quarter-point exact tolerance on the joint date and magnification split, and on the volume folds. Check all noise levels against full search using a wider one-point tolerance and no more than one percentage point of paired spoils per condition.
* Count a simpler policy as dominant if it matches or beats the primary on mean requests, exact accuracy and strict accuracy, with at least one strict improvement. A dominated policy cannot be promoted. Compare with simple, four, six, fixed and cache. Use 1e-12 tolerance for floating-point ties.

## Decision logic

Fit an extra-trees classifier on each training split. Build labels from the operator setting on training volumes only. At each possible recorded setting, consider the 27 nonempty-per-axis combinations of measured signed neighbours. Retain cases in which all selected neighbours have lower multiscale energy. Features include a six-bit observation mask and local changes in 15 log energy features per neighbour. Fill missing contrasts with zero and supply the mask. No coordinates, boundaries, rewards or acquisition metadata enter the policy.

At inference, consider stopping only if the current multiscale score is at least as large as every score seen so far, at least one unit neighbour per axis has been measured, and every measured unit neighbour is lower. Compare simple stopping at this first opportunity, a four-side check requiring both focus directions and weak-axis agreement on all measured sides, and a six-side check requiring weak-axis agreement. Separate tree thresholds of 0.9 and unanimity test sensitivity. The short fixed alternative runs the same combined policy with one fewer request. The late reference omits the two final corrections.

The cache policy follows the original virtual budget, reuses observations and delays returns to previously visited settings. It physically visits each requested new position and the final STOP setting by the shortest single-axis route, paying each intermediate move. No new support can enter the policy through intermediate observations. Verify deterministic outcome parity. Any extra jump or drift sensitivity must be visible. Retain this as a separate movement control regardless of the primary decision.

## Verification

Run the five upstream volume folds at 25 and 50 requests with three network seeds. Run the joint date and magnification exclusion with 33 known volumes at 25 and a date exclusion at 50 with seed 325. Reuse the earlier 16 starts per volume and fixed noise draws at 25. Recompute the raw image features with fresh perturbations on each acquisition. Compare the earlier and current combined and late paths. The original clean data and perturbations are all reused. Log calibrated-image caveats. Inspect the loss locations and the empirical errors among early stops.

For PPO, audit the 15 archived fold and seed command logs from author checkpoints. Neither new training nor redistribution of weights is implied. Compare exact STOP under identical move permissions and allowable move counts. Recount each path with initial frame charged and at most cap minus one movements. If no STOP is issued by then, mark a timeout unless the simulation already exited. Do not equate requests to wall time. Compare only the five volume folds. The original PPO splits mix dates. No synthetic date-held-out PPO claim.
