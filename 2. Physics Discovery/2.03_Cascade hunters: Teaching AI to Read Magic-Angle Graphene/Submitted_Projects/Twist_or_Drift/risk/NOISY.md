# Calibration and instrument noise after binary selection

Follow-up to BINARY. The worst-field native ranking improved but
HF2 still produced too many false calls on simultaneous changes.
This is development on the same simulated materials. No real data or
scored competition outcome enters. Treat BINARY as calibration data.

Compute a 96th percentile of negative binary scores separately for
each of the 3 fields x 4 fixed material backgrounds, equally weighting
source families in each cell. Use the smallest observed value at which
the empirical cumulative weight reaches .96. Take the maximum of these
four values for HF2 and the maximum of the other eight for LMF and HF.
At test time choose the HF2 cut when the original survey selector gives
HF2 probability at least .5, the other cut otherwise. Alarm above the
selected cut. Always blend scores with the original continuous weights.
There is no dependence on true solver at inference. The two thresholds
use native observations only. Freeze before testing.

Use six new matched draws (seed 912820) for the 44 complete origins in
the three-field test. Acquire twice with identical nuisance values and
noise draws. First use the normal noise and then multiply the three
target noise scales by 2.5 as in the paired acquisition study. Keep the
survey unchanged. Use native and uniform renderers. Reuse all BINARY
networks without training. Check agreement of the selectors and the
interventions across noise levels. Neither labels nor sibling predictions
may be used in a decision.

Primary test: under normal native measurements, require a point false
alarm rate of at most 5% and sensitivity of at least 50% in EVERY
field and EVERY background (12 cells including fixed material). Does
that same rule pass under excess noise? Report each condition and
interval separately, using 20,000 matched family resamples, seed 912821,
and equal weights for all 12 families. Also report the minimum
conditional AUC over fields vs equal pooling of the four banks as in
BINARY, with paired 95% intervals. Uniform rendering and a single global
cut (maximum of both) are diagnostics. This is an empirical target,
not a formal guarantee for a future material or population.
