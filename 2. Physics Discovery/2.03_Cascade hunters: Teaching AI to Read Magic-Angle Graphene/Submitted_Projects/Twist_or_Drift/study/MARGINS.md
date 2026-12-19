# Can we recognise a bad angle without its label?

Follow-up to TILES, after the 15/16 conditional CT-QMC misses and after the
review suggested looking at the runner-up. The 48 plus 96 fresh solver
materials were previously used for change identification. We now use them for
a different outcome, absolute recovery of the angle in each piece of a single
noiseless map. No claim of an unseen dataset. No re-estimation of the challenge
tables. The first 48 materials are for development. Hold the behaviour of
the remaining 96 aside for this experiment. We have no prior tile scores on
any of the 144. The purpose is to see if very unstable angle calls also happen
for intra-solver mismatch and whether an ambiguity warning actually helps.

## Estimation

Use the native nearest-row forward observation and nearest-row fit of TILES.
Retain all eligible materials. The predicting library has only its original
86 points. Each of the 144 sources differs on all three coordinates from the
public grid in their joint triple, and its angle is absent. Fit the full
survey and the primary 16 disjoint tiles (indices 0:160 by 0:64). Use the
same fitted instrument, 4 blurs, 289 gate maps, 117 bias corrections and
ratio of tunnelling weights fixed to unity, float64. Also evaluate the exact
known instrument. Cross-check all fitted winners with the CPU. High scores
indicate risky estimates. For each tile define:
- Margin warning = minus log ratio of runner-up loss to best loss. Runner-up
  is the best template at a *different angle*. Clamp losses at 1e-12.
- Loss warning = minimum loss over all fitted materials.
- Disagreement = distance of the tile angle from the fitted survey angle.
  This requires an additional measurement. It is an information advantage.
- Geometry only = training miss rate at each of the 16 tile positions, using
  the first 48, no dependence on the measured spectrum.

## Decision and comparisons

An error is over 0.02 degrees from truth. Primary quantity is the tie-aware
probability of ranking a miss above a hit *in the same map*, averaged across
the 96 maps with both outcomes. Record all-miss and all-hit counts separately.
A margin useful beyond absolute fit must have mean area at least .75 and
exceed the loss warning by .05 with lower 95% limit for the difference
above zero. Resample whole families of four angles within each of the two
48-point catalogues, 20,000 percentile draws (PCG64 seed 912568).
If fewer than eight families in either catalogue have a mixed map,
report only a descriptive comparison.

Secondary: keep the eight lowest-risk windows per map for each score, splitting
the mass equally at the boundary when scores tie. Use all maps. Compare error
rate with 16 tiles pooled, geometry alone and the single full survey. Compare
the known instrument. Give counts for >=15/16 misses, and for >=13/16 angles
at least .04 from their own full estimate. These cutoffs describe the earlier
one-point CT-QMC result and are not validation of a solver classifier. No
bootstrap over windows, no estimator adapted to any of these results.
