# Resolve only the field that matters for model choice

This is an adaptive follow-up. The three-way selector detected HF2 on
all native surveys but confused LMF and HF, failing the planned test.
On those prior observations the triad classifier performed well on both
of these confusable fields, so no distinction is needed for model choice.

Freeze a binary rule before drawing fresh acquisitions. Let p be the
probability of HF2 from the four frozen three-way models (average logits,
then softmax). Use p times the HF2 specialist score plus (1-p) times the
three-field score, with no refitting. This uses two detector banks and
the survey only to set the weights. Compare to the equal four-bank pool,
the direct average of the two relevant banks, and the previous rule.
Keep the same 44 off-grid origins, all eight targets, both renderers,
four drift regimes, six replicates, and existing trained weights. Only
the instrument draws are fresh, seed 912800, matched between methods.
Development on prior data from these materials is explicitly acknowledged.

Primary requirement on native draws: minimum family-averaged conditional
AUC across three fields of at least .91, at least .025 above the equal
four-bank pool, a positive paired 95% lower bound (resample the same
12 families for all methods, recalculate the minimum in each of 20,000
draws with seed 912801), and no field losing over .03 vs that pool.
Report uniform rendering and support restrictions separately. Report
false alarms and sensitivity at zero with both material parameters
changing. Operating errors are separate from discrimination. Do not
attribute unseen-model safety or generality to these conditional results.
