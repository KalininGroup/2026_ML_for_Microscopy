All six reads are used. Here is the design.

## Verdict

I would not test a loss warning statistically. Most of it follows from the 2 px contract, so scoring it against labels would mostly confirm arithmetic. The test worth running now is one the frame regression and site queue never tried: does the signed change in a spacing between the raw and smoothed readouts tell an operator which value to distrust? It needs no fit and covers spacings that survive smoothing.

## Problems in the earlier math

- The loss label is a step at 2 px. Of 511 U-Net losses on Wei, 292 have their worse endpoint 2 to 3 px from a smoothed detection. The 3 px rerun records 538 losses, yet only 219 of the 511 stay infeasible there, so I infer the list changes membership with the radius.
- The site queue used raw peaks unlinked at 2 px. If a lost reference has its raw match e px away, that peak is only guaranteed clear of smoothed detections within 2 − e px. Raw offsets on Wei have median 0.43 px and 95th percentile 1.60 px. With ten slots the best queue reached 64 of 511 lost pairs and the random queue 53.
- wei-0265 and wei-0269 hold 235 of the 511 losses, so pair-pooled numbers mostly describe two fields.

## Proof, no labels

Link raw to smoothed detections one-to-one at 1 px. Every missing-candidate loss (all 511 here) with raw offset up to 1 px then has an unlinked endpoint. So does every loss whose worse endpoint is over 3 px from a smoothed detection, which covers the 219. If a spacing changes by more than 2τ, one readout misses any true value by more than τ. Agreement proves nothing, because a shared bias leaves the change at zero.

Known-answer fixtures:

- Identical inputs raise no flag.
- The audit's line example flags only the dropped pair.
- All 23 wei-0022 pairs show an unlinked endpoint.
- A local-maximum reader on two equal Gaussians of width s and half-separation a returns x = a·tanh(ax/s²). The pair merges once its separation is at most 2√(s²+1) px after the filter.

## Measurement

**Hypothesis.** Smoothing pulls close neighbours together, so a spacing that contracts by at least 0.5 px is worse in the smoothed readout more often than a spacing picked another way. Pulls cancel inside a perfect lattice, so I expect flags at dumbbells, edges and defects.

**Rival.** The change is raw noise averaging out, the sign carries nothing, and large changes mark spacings that smoothing improved. The starter's mean matched error on Wei does fall from 0.99 to 0.76 px. The U-Net's stays at 0.58.

**Outcome.** Labels enter only afterwards. Take reference spacings matched in both readouts (for the U-Net on Wei, 11,650 at 1 px and 16,785 at 3 px). One is harmed if its smoothed error exceeds its raw error by 0.5 px.

**Equal budget.** Where a field has n contracted flags, each control flags its top n of the same linked spacings. The controls are largest unsigned change, shortest raw spacing, lowest endpoint confidence and seeded random order. A flag with no reference spacing counts as needless. Choose the strongest control on the 96 development parents.

**Unit.** The label group on Wei (64) and the parent on synthetic (404), each detector separately, with 10,000 whole-group draws.

**Thresholds.** These are my judgments, to be locked before any run.

- Below 200 harmed spacings or 15 groups, report insufficient evidence. The U-Net may land there.
- Support needs 10 points more harmed spacings per flag than the strongest control, with a lower 95% limit above zero.
- The sign must hold in two of three scale bands, without each repeated series, without the two heaviest fields, and on synthetic.

**Disconfirming results.** A tie with unsigned change means the sign is useless. A tie with shortest spacing means the second readout is unnecessary. An opposite sign on synthetic blocks a transfer claim.

## Output on the image

Draw every raw predicted spacing on the raw image:

- Grey if kept.
- Orange if contracted, labelled with the change in px (and pm on Wei).
- A red ring on an unlinked endpoint, with an arrow to the nearest smoothed detection.

Beside each flag, plot intensity along the pair axis from both versions so the reader can judge the valley. For a flagged spacing the supported decision is to report the raw value or neither.

## Where it breaks

- The formula assumes equal isolated peaks and a local-maximum reader. The U-Net takes centroids of thresholded blobs after min–max rescaling, so its changes need not be local.
- Dense false detections can create wrong links. wei-0268 gained 5,273 unmatched predictions.
- Wei labels were hand-placed then Gaussian-fitted, with no repeat annotation, so 0.5 px of harm may sit inside reference error.
- Half a pixel is under 4 pm in the finest band and over 7.5 pm in the coarsest.

## Coverage

I am Claude Fable 5.2, and the effort setting is not visible to me. I ran no code, consulted nothing external and changed nothing.

**Inspected:** the files embedded in the brief, plus six reads: `lists/Part00.csv`, `Writing.md`, `Assignment-audit/by-field.csv`, `Learned/results/wei/tolerance.csv`, `Learned/localization.csv` and `Learned/results/wei/queue-summary.csv`. The 235 is my hand sum from `by-field.csv`. I read the queue file's "potential" column as lost pairs covered. The tanh relation is my own derivation and needs the fixture to confirm it.

**Not checked:** any image or overlay, the detector and scoring code, `by-spacing.csv`, per-frame tables, the Generalization and Review-budget folders, inventory parts 01 to 19, file hashes, and the papers themselves (I relied on the reading notes).

**Missing:**

- specimen identities and the U-Net training manifest
- repeat annotations for a reference error floor
- pair identities at 1 and 3 px, and the 2 px shared-spacing count
- the queue's pool size
- a microscopist's stated tolerance in pm
- ParticleLocSeg calibration
- vetted independent crystalline images

**Credit:** Wei, Blaiszik, Morgan and Voyles for the benchmark; Eliasson and Erni for ParticleLocSeg and the U-Net; the DL4EM starter (Kazimi); Codex's audit and learned study for every number above. Valley depth follows Thornley et al., and overlap bias follows De Backer et al. and Mukherjee et al. The merge limit is the textbook Sparrow criterion.