# Can training on two solver fields protect a third?

Follow-up to RESCUE.md, registered after its outcomes. The HF stress
on the original 86 coordinates was seen in FIELDS.md. The new HF
calculation on 48 interstitial coordinates has not started yet.
The LMF and HF2 coordinates and previous tests on those models are
known. The same 48 candidate coordinates will be used to screen all
three solvers together. No new training, threshold tuning or choice
of detector after the HF runs. No measured scans enter this test.

Use the same rendering, validation, full signed intervention support,
six replicates, four sensor drifts and two grids as RESCUE.md. Every
source and all eight members of at least one signed intervention
block must be eligible under all three solvers. Generate fresh
noise, by seed 912680, matched across solvers and classifiers.
Freeze all three ensembles by reusing the existing locked weights
from RESCUE.md, SHA256 of lock
70a452d487dbd3c5326e3f76482ca37e608697283adce3f59dfe9face90669de.

Primary endpoint: angle discrimination on HF, the field missing
from training. Native geometry. Use equal weight on the three
nonempty backgrounds of RESCUE.md (dielectric constant only, ratio
only and both) and equal weight for each source dielectric/ratio
family within each. Compute the matched difference, mixed LMF/HF2
minus the original LMF-trained ensemble, and its 95% percentile
interval from 20,000 paired family resamples, seed 912681.
Call the test positive if the mixed ensemble reaches 0.85 AUC,
the difference is at least 0.05, the lower endpoint exceeds zero
and at least eight families are evaluable. The two training rosters
differ. The primary contrast is a comparison of actual systems.
Report the HF2-only ensemble trained with matched examples, and
the number of times simple averaging of all three ensembles'
logits would improve the worst solver (descriptive, one comparison
per geometry). No result of these comparisons replaces the primary.

Show the zero-cut sensitivity and false alarm rates. Recount
conditionally on supported queries only. Repeat the same
classification metric separately for epsilon and ratio with each
other pair of factors as backgrounds. Flag accuracy at zero is a
secondary diagnostic only. This is inference of a *change* of a
known size. It does not estimate an absolute angle or dielectric
constant. Use the same scoring code on the old LMF/HF2 prediction
tables as a regression check before interpreting the new HF test.
