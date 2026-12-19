# Can a fixed image region help on simulated paper?

Private 3.25 study, 17 December 2026. Preserve the prior two sites for diagnosis. Test in eight new nonoverlapping views on the same simulated paper and one view on each of seven other known specimen templates. This is a within-model screen. The unit is a field, grouped by template for comparisons across materials. There is only one paper model. Eight starts per field span all sign combinations with mixed one- and two-step offsets. Never compute an independent-trials interval from these starts.

## Decision rule

Primary outcome is exact final focus and both stigmators at the nominal wide-view target. Keep all starts, including those flagged for review. Advance strongest-tile search for further testing only if it gains at least 10 percentage points over full-frame search on paper, wins strictly in at least five of eight fields, remains positive after omitting any one field, beats both centre and random cropping overall on paper, and loses no more than five points across the other fields. No claim of speed without fewer requests. Report paired wins and losses, visits, travel and final errors. No replacement of the recorded-data controller.

## Controls

Use the prior fixed classical sequential search. Charge wide 250k first and last views and up to 23 intermediate images at 500k, half display gain. Cap each run at 25 images. Use matched noise seeds at the same acquisition number. Simulate once for identical trajectories. The evaluator assigns a single hidden wide-view reference per field. Neither policy nor crop choice receives the reference, height map or absolute offset.

Use full view or one of nine overlapping 194-pixel square regions. Choose once from the first paid narrow view and keep that region fixed. Rank the smaller eigenvalue of the average smoothed gradient tensor. A shared noise subtraction cannot change the order. Include the centre, seeded random, weakest region, and a secondary policy that crops only if full-frame energy is below twice an estimated white-noise floor. Assess warning counts including misses with no warning. The floor is a diagnostic approximation.

## Changes agreed before the freeze

After the reciprocal critique, use a separate noise estimate in each region and rank energy minus that estimate. Retain the raw ranking as a secondary control. Score all nine fixed regions so the primary method must also beat the exact average of a uniform random choice. Report the retrospective best possible selection per start as an upper bound only. Report focus and stigmator accuracy separately. Compare the weakest curvature direction to the ideal single-orientation prediction with the absolute cosine, as an exploratory diagnostic. The screen proceeds even if both old sites lack an interpretable peak. Selecting locations by success at previously studied sites would constrain the failure analysis. No second tuning phase.

## Mechanism

In separate evaluator-only sweeps compare original depth with depth held at the reference only in the blur calculation. Require identical pre-blur image hashes. Compare clean, quantized and 16 noisy versions at 35 poses per site. Verify the first delivered frame exactly. Sites 0 and 1 are old. Sites 2 to 9 correspond to new policy fields 0 to 7. A strict positive centre margin over the six axial neighbours that disappears on adding noise suggests noise sensitivity. A negative clean margin restored by flattening implicates depth in the simulated blur. Count through-focus maxima as numerical peaks only. Fit a local quadratic to log mean energy over 27 poses. Treat curvature as interpretable only with a positive definite negative Hessian, condition number at most 100 and R² above 0.8. A failed fit cannot establish a ridge. Compare the observed local peak with the nominal position. These diagnostics cannot determine a physical operator's preferred focus.

