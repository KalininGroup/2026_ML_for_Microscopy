# Does adding the second score help?

Two models see the same simulated observation. A logistic regression
combines their angle scores using both linear terms, both squares and
their product. Each fit omits every calibration block that touches the
held-out source family. It can learn from both numerical paths. The
rule receives only the two scores at evaluation.

The native, reversed-path ROC area against stable material was 0.794
for the original score and 0.776 for the quadratic combination. With
one or both other parameters changing, it rose from 0.902 to 0.912.
At the conservative cut, sensitivity averaged over those three backgrounds
fell from 5.1% to 2.5%. The ranking gain failed to improve that decision.

Eleven source families participate. Some target materials overlap across
the calibration and evaluation sets. Excluding every family that could
appear among the test targets leaves only five estimable folds. The
protocol and results cover both definitions. The original networks had
seen these coordinates in development. No held-out-device interpretation
is warranted.

The separate post hoc fit uses all reversed-path labels to train and to
evaluate a particular quadratic model. It is an optimistic in-sample check.
It cannot bound the performance of other classifiers or the information
in the two measurements.

Run these from the project root. The optional second command requires
a writable scratch directory.

~~~bash
python duo/duo.py --paths results/path_effect --safeguard safeguard/results.json --out duo/results.json --verify
mkdir -p work
python duo/posthoc.py --paths results/path_effect --out work/duo.json
~~~

The [frozen protocol](PROTOCOL.md) and [time record](FREEZE.txt) precede
the joint analysis. The record uses the released paths for the same
input hashes. The descriptions in executable files are historical.
The interpretation above limits inference to the fitted rules.
