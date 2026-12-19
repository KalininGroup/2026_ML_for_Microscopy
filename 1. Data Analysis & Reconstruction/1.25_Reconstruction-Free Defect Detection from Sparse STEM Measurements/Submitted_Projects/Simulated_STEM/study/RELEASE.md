# Evidence guide · Sparse STEM

[Repository overview](../README.md) · [Run the checks](START-HERE.md) · [Interactive results](RESULTS.html) · [Table index](science/data/README.md)

**Which time belongs to which reader?** The paper reports an archived convolutional neural network (CNN). The demonstration runs a physical lattice reader. Both studies use sparse observations, but the tasks, timing boundaries and populations differ.

| Question | Where to look | What the result covers |
|---|---|---|
| How quickly did the trained detectors rank sites? | [Paper table](../paper/comparison.csv) · [Timing rows](science/data/cnn/timing.csv) | At 20% sampling, warm times were 52.34 ms direct, 71.48 ms after local filling and 107.28 ms after Fourier filling. The archived one-thread clock excludes mask generation, scanning, transfer and human review. |
| Where did noise matter? | [Five settings](science/data/cnn/emseek.csv) · [Paired effects](science/data/cnn/effects.csv) | Direct and local first cleared our pooled 90% precision and 75% recall targets at 20%. Neither passed both on added-noise views alone. The two views share the same 21 reused simulated originals. |
| Can the decision threshold move between cameras? | [Field-wide transfer](science/data/transfer/summary.csv) · [Study notes](science/EMSEEK.md) | At its original cutoff, direct detection found 2,570 of 11,920 targets and flagged 50 of 80 intact fields in the noisy transfer test. Geometry, camera and annotation conventions changed together. |
| How fast were the optimized physical readers? | [Timed comparison](optimized/EVIDENCE.md) · [Timing controls](science/data/timing/contrasts.csv) | A separate panel of 48 simulated fields gave 38.83 ms direct versus 59.51 ms after completion. This clock includes mask and packet preparation. It supplies no accuracy estimate. |
| What if inspection capacity is fixed? | [Physical comparison](science/README.md) · [Counts](science/data/confirmation/summary.csv) | The 564-field simulation gave direct 737 extra hits and 350 extra false calls at the calibrated cutoffs. At exactly 150 reviews per view, completion found 34 more targets. |
| Can a correct first choice go unreported? | [720-field test](evidence/recovery/README.md) · [List rule](science/READOUT.md) | The separate Max96 completion rule ranked the right site first in 360 of 384 single-defect views. Its threshold blocked single-site lists, leaving zero successful single-defect fields out of 192. |
| What changes if candidate positions are supplied? | [One-inspection experiment](../follow-up/README.md) | The reader receives 64 candidate positions and one inspection. This comparison cannot resolve the field-wide transfer failure. |

## Reproduction limits

The [table checker](../check_results.py) verifies arithmetic and agreement between archived records. The [notebook](Study.ipynb) opens with archived CNN results. Its separate [physical example](example/README.md) uses a deterministic drawing, measured positions and known targets. The [historical method](CNN-METHOD.md) documents the original split and calibration. The CNN fitting and inference code, trained weights and raw EMSeek inputs are excluded.

Before applying either reader, check the [sampling pattern and input assumptions](INPUTS.md) on known defects and verified intact fields. Empty or withheld lists are inconclusive. The experiments establish no hardware speedup, dose saving or universal sampling minimum.

[Statistical limits](STATISTICS.md) · [Verification scope](VERIFICATION.md) · [Source and license records](ATTRIBUTION.md) · [Contributions and assistance](../CONTRIBUTIONS.md)
