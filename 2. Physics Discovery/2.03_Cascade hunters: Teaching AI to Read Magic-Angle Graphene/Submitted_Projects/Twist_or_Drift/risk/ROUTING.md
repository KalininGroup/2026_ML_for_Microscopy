# Can a single survey select the better of two change detectors?

Registered after RESCUE.md and the old angle regression test in
UNSEEN.md, before training a selector and before seeing any HF
results on the 48 new points. We saw on the earlier LMF/HF2 test that
the HF2 specialist ranks changes better under HF2, yet often fails
under LMF. A chooser that looks at the survey alone might preserve
both strengths. This is a separate secondary experiment on the
same fresh draws as UNSEEN.md. It does not change the primary model
or endpoint of that test. Files, names, solver outputs, labels and
target measurements are excluded from the selector inputs.

Use the 2,880 training surveys from the mixed arm of RESCUE.md. No
additional simulations for training. Predict LMF vs HF2 from the
downsampled 81 by 33 voltage map, every other row and column, using
the same column standardization and one-channel classifier as in the
single-target control. Use a two-way output. Four seeds 912690 to
912693, cross-entropy, label smoothing .015, 32 epochs, batches of
96, AdamW with .012 weight decay and constant learning rate .0005.
Average the four logit differences and pass through the logistic
function to obtain p. Freeze the weights before test access.

Use the shared survey for each set of four matched drifts.
Combine the mixed angle score and the HF2-only score using weights
1-p and p. Use exactly the new simulated observations in UNSEEN.md.
Predeclare the primary two-field score as the minimum of the native
within-family angle AUCs for LMF and HF2. Compare to the stronger
of the two component detectors under that same worst-field rule.
A gain of at least .02 with a lower limit above zero and no loss
above .01 on LMF vs the mixed detector would be positive. As a guard
against shortcut learning, also require balanced field-classification
accuracy above .75 on the two fields using just the single survey.
Use 20,000 paired family resamples, 95% percentile limits with
seed 912695. Re-evaluate the minimum within each bootstrap draw.

Report an equal mixture, an oracle that knows which solver generated
the data, a hard choice at p=.5 and the uniform renderer as secondary
diagnostics. Show the zero threshold false alarms and sensitivity.
For the third field HF the selector was never taught that a third
solver exists. Report this case separately and test a guard against
unseen inputs of no more than .02 AUC loss on HF against the mixed
method. The two-field and unseen-field outcomes must both be reported.
A solver identifier would have no direct interpretation in a microscope.
