# Choose a detector from the survey alone

Follow-up to TRIAD. Training three fields helped HF but lost on HF2. The
two-class router confused HF with LMF. Test the direct three-way extension
on fresh instrument draws. We know the performance pattern on the same
material grid, so this is a development study on familiar fields. It is
not extrapolation to new physics or a held-out device.

Train four three-way survey classifiers as in ROUTING except seeds
912790 to 912793, using only the 2,880 surveys from TRIAD, 960 per field.
Average their logits and apply softmax. Use this single probability vector
from the survey to mix the paired angle scores (log odds) from the LMF+HF2
mixture for LMF, the HF2 specialist for HF2, and the three-field network for
HF. Do not select on any targets or use simulator identifiers at inference.
Freeze the four selectors before reading fresh evaluation draws.

Use all 44 complete origins from the same three-solver cube, seed 912794
and six new matched replicates, both renderers, all four drift regimes.
Evaluate exactly the same four detector banks as in TRIAD, their equal
logit pool, and our selector. Contrast with the four-bank average to
match available training information. Use TRIAD's family mean conditional
ROC area, excluding the stable background. Resample the same twelve
families across fields jointly 20,000 times (seed 912795), recalculating
the minimum over fields each time. Primary success requires native
minimum at least .90, gain of at least .025 over equal four-way pooling,
a 95% paired lower bound above zero and no field drop exceeding .03.
Report uniform rendering, support-restricted sensitivity, zero-cut false
alarms, success against single-bank TRIAD and survey classification
accuracy as secondary results. The extra training and the use of model
signatures in the simulator limit interpretation.
