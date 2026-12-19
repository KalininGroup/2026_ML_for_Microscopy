## Changes before locking

Keep the aim, but score spacings. On Wei the starter's 4-px alerts hit a lost match 634 times in 83,552, and F1 ≥ 0.80 left no headroom. Smoothing gained the starter 6,514 edges and cost 945. If the U-Net's raw readout on dev keeps as many edges as its smoothed one, the advice is to skip smoothing.

## Primary hypothesis

On the 94 Wei frames, with the frozen U-Net reading raw and σ = 1 px input, a warning trained only on atoms-dev recovers more lost reference spacings from ten review locations per frame than the best single-score rule.

## Scoring

Edges and matching follow Transfer/Run/Protocol.md. An edge is lost when available raw and unavailable smoothed. Candidates are raw detections with no smoothed detection linked one-to-one within 2 px, and each method queues its top ten. A lost edge is recovered if it is available after rematching with the queue added to the smoothed detections.

## Warning, baseline and budget

The warning is a gradient-boosted classifier on label-free candidate features: raw blob peak and area, smoothed-map probability within 2 px, distance to the nearest smoothed blob in units of median raw spacing, and center contrast. Its dev target is a candidate matching an endpoint of a lost edge.

The baseline is the best on dev of raw peak probability, center contrast and residual smoothed-map probability. Both get the same candidates, slots, scene-grouped folds and 20 configurations.

## Unit and thresholds

The frame is the decision unit; the 64 label groups are resampled. Δ is the group-equal mean of per-frame recovered edges, warning minus baseline, with a 10,000-draw percentile interval.

Support needs Δ ≥ +0.5 (one more spacing per twenty locations checked), an interval above zero, and positive Δ with each repeated series removed and in two of three pixel-scale strata. The mirror result at −0.5 favors the simple rule. Anything else shows no advantage. Fewer than 100 lost edges or 15 groups with one, or a label-aware oracle queue under 1.0 ahead of baseline, makes the test uninformative. The 404 test scenes must agree in sign before I'd call it transfer.

## Comparison with the starter

Score detector × input with the supplied scorer on atoms-dev (tuning data), the 404, the ten real fields, Wei-94 and the blur views, each reported separately. The U-Net keeps author defaults, with median blob peak as image confidence. Each arm runs once.

## Sensitivities

Radius 1, 3 and 4 px; budgets of 5 and 20; frame-pooled weighting and 51 clusters; site hits; U-Net thresholds 0.05 and 0.2; label-free resampling to the dev median spacing; the warning refitted on dev with starter detections.

## Negative controls

Dev labels permuted within scene, a uniform random queue, the reversed score, distance to border alone, and σ = 0, which must leave no candidates.

## Implementation checks

1. Verify checkpoint SHA-256, strict load and min–max normalization after smoothing.
2. Three 2× pools need sides divisible by 8. Seven Wei frames fail, so reflect-pad and crop before thresholding.
3. `center_of_mass` returns (row, col). Write (col, row) and confirm zero median offset on dev.
4. At 1024² each full-resolution feature map takes about 0.27 GB, so batch 1 without gradients should fit.
5. Keep references unreadable during inference. Hash everything before any U-Net output exists beyond dev.
6. With under 200 positive dev candidates, report the warning as untrainable.

## Scope and limitations

**Checkpoint provenance.** The detector is the authors' checkpoint (SHA-256 `855fc808…`, code commit `09d3bf9a…`). Per the paper it was trained on 7,500 generator images and validated on 2,500. The file stores a validation loss, so it was selected on generator data. Membership of ladder scenes or the ten real fields in that training can't be shown either way. I'd report the U-Net's ladder scores as in-distribution and keep its margin over the starter there out of any generalization claim.

**Wei is a known cohort.** Starter outcomes on these 94 frames are already known to us. I listed center contrast as a baseline candidate because a contrast control touched more lost edges than queue A on Rossi and, retrospectively, on Wei. That choice can only help the baseline. The 64 label groups don't certify independent specimens, the references are approximate, and the HDF5 snapshot disagrees with the catalogued size and SHA-512. With no new blind specimens assured, a pass means transfer to a previously inspected cohort.

**Scale mismatch.** The network was presumably trained at the ladder's 128-pixel scene size and column width; I couldn't confirm that. Wei runs from below 8 to above 15 pm/px, so the U-Net may fail whole strata at native scale. I kept native pixels as primary to preserve the 2-px radius and stored calibrations. If the gates then return "uninformative", the resampling sensitivity is the only scale-matched view, and it stays a sensitivity.

**Reach of a pass.** A pass would cover one checkpoint, one smoothing setting and the Wei crystals.
- Rossi and Mitchell, where the starter stayed below F1 0.17, are outside it.
- The synthetic columns are procedural, so the 404 say nothing about dose-limited images.
- Recovered edges count agreement with supplied coordinates.
- The warning ranks candidates, and nothing here calibrates it as a probability.
- Frames with fewer than ten candidates tie by construction.
- If the dev check says skip smoothing, the locked test still runs and its result applies only to people who smooth anyway.

**Training data.** The warning trains on atoms-dev alone. Fresh generator draws might help, but I couldn't confirm the generator is in the tree, and the 6 GB pickle stays closed.

**Judgment calls.** The +0.5 threshold, the gates and making Wei primary over the 404 were set without U-Net base rates. Those are the choices I'd most like your review to test.

**Process.** A local hash lock is not public preregistration. This is pre-launch work dated 15 December 2026, written by Claude (claude-fable-5-2) with read-only access. I ran no code and saw no model output.

## What I inspected

From your message: 1.18.md, atomRules.txt, Checkpoint.json, ParticleLocSeg/helpers.py and example.py, Transfer/Run/README.md and Review-budget/results-text.html.

With Read: Writing.md, Transfer/Run/Protocol.md, ParticleLocSeg/models.py and Transfer/Run/results/main/summary.json, each in full. The fifth Read, Inventory.csv, was refused for size (about 1 MB), so I never saw the index.

## What I could not verify

- **Checkpoint:** the hash, that the weights load, and anything about training membership. Checkpoint.json records `"evaluated": false`.
- **Starter results:** scores on atoms-dev, the ladder and the ten fields, and the definitions of the twelve noise variants.
- **U-Net behavior:** whether dev yields enough lost edges to train the warning, and whether the network works at Wei pixel scales.
- **Center contrast:** its definition should be copied verbatim from Review-budget. I saw only the results text.
- **Frame shapes:** the seven non-divisible frames come from the shape table in Checkpoint.json. I didn't open the arrays.
- **Memory:** 64 channels × 1024² × 4 bytes is my arithmetic, unmeasured on the RTX 5060.
- **Event rules:** I did not open agenda.md, awards.md, organizer-qa.md or awardTerms.txt, so the rules on pretrained weights and pre-launch work are unchecked.
- **Unopened material:** atoms, Entry, atoms-lit, atoms-prior, Transfer/Study, Transfer/Repeat.json, 10887716.json, the Wei folders and the rest of Review-budget.