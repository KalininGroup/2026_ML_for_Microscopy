# Can a frozen joint-change detector survive a change of solver?

17 December 2026 UTC. This diagnostic is additional to the 96 unseen-material
test in PLAN.md. We inspected the LMF results on the 48 test materials and
the single-material comparison of three interaction terms with CT-QMC.
The 172 orbital-dependent sweeps are in progress. No old predictions,
decisions, weights or thresholds change.

Apply the eight fixed mixed-change networks, originally trained on supplied
LMF spectra, to independently solved LMF, HF and HF2 (interaction/FIELDS.md)
at the original 86 parameter triples and 11.6 K. This is a new forward
model at *familiar coordinates*. LMF constitutes a matched reference,
including original training coordinates. No training on either orbital field.
Select materials with all three CPU-verified solutions eligible under the
same screen as the measurements. Select source triples with at least one
complete local cube of (.02,2,.10) steps among those materials. Report all
losses of coverage. Retain all complete signed directions when
available, never mix the solver within a survey and its follow-up.
Generate six repeats per source with seed 912448, four drift regimes, native
and uniform supports, full gate span and exactly the same directed pairs,
instrument and noise for every solver. No refit on new examples.
Repeat with all alternatives in each block constrained to the common gate
range as a sensitivity by discarding whole matched blocks wherever any
rendered point exceeds available filling support across any solver or renderer.

The primary statistic is the mean within-family ROC area for detecting angle
change in the three changed backgrounds, native support. Each family, then
each background, receives equal weight. For each of HF and HF2 require
AUC >= .90 and a decrease from independently solved LMF <= .05 to call
transfer robust. Require at least 8 source families for that comparison.
Report paired family resampling intervals for changes (20,000 draws, seed
912449, 97.5% each), the four false alarm and detection rates under all
three already fixed cuts, and the accuracy of the change flags for ε and
ratio separately. The empirical target for the safer cut remains <= 5%
conditional false positives and >= 70% conditional sensitivity for all three
changed backgrounds. Do not select a replacement cut on this test. Any
physical interpretation remains conditional on the three simulators.
