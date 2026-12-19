# Can we close the gap on the missing physical model at fixed training cost?

Follow-up after seeing the third-field detector results. Equal
logit pooling across three ensembles has so far been the strongest
by the worst-field criterion. The two-field estimator lost accuracy
on the third model. We will compare training on all three directly
against these two alternatives. The same 48 test coordinates have
already been used in development. Fresh test draws are independent
of previous instrument draws conditional on a material. The new
observations are not new independent devices or a new physical model.

Keep the mixed arm of RESCUE.md as the training design. For each of
the 2 x 4 x 2 cells (physical model, drift, renderer), replace 60 of
180 blocks with an HF rendering. Use one RNG, seed 912780, sampling
without replacement in cell order 8 times the model number plus the
drift/renderer index. Use the same signed cube choices, measurements
and random numbers. Check a reconstruction of one original example
in each cell. Final training roster 960 blocks per solver, 23,040
pairs, 8 networks, the exact original architecture, order, seeds,
epochs and optimizer. Freeze all weights and verify the row counts.

Evaluation on the same eligible source list as UNSEEN.md, using
seed 912781 for six fresh draws, paired across all three solvers
and across methods. Primary endpoint is the worst native conditional
angle AUC across LMF, HF2 and HF. Source family and filtering as in
UNSEEN.md. Require an increase of at least .03 over the previous
equal logit pool, a lower 95% limit above zero and a new minimum
of at least .87. Guard against losing over .03 vs two-field
training on either LMF or HF2. Resample entire starting families
20,000 times, percentile interval, seed 912782. For both competitors
compute the minimum inside each draw. Also report arithmetic mean
over fields, the two-field scores, each specialist and the equal
mixture of all four ensembles, the uniform rendering, and zero-cut
error rates. These are secondary outcomes. No recalibration or
weight optimization on test results and no change to the original
two prediction files.

Only the training arm named triad is new. The equal pool reuses
24 neural networks from prior experiments and the two-field
comparator uses eight. The new detector has eight. All three
physical models represented at test are present in its training
set. This is a fixed-budget comparison with an expanded training
roster, not evidence that the next, fourth solver will generalize.
