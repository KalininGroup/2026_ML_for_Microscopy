# E16 (post hoc): outer segmenters trained with painted carbide shells; choices fixed before any E16 number

Written 2026-12-15 23:06 EST. No E16 model has been trained and no E16 code exists.

## Why, and what had been seen

The steady under-call on the two Q980_9h_AC Overviews has a visible cause. On 15 Dec, after all earlier results, the main models' misses on those fields were drawn over the slow BSE image: the labelled carbides have a dark core and a lighter shell, and the models miss mostly the shell (81 % and 38 % of the light interior on the fast scan, against 4 % and 1 % of the dark core). The other two specimens show no comparable shell, so the fold that holds out Q980_9h_AC cannot learn it from its training images.

Wiengmoon, Chairuangsri and Pearce (2004), ISIJ Int. 44(2), 396 (read in full) describe such a structure in a destabilised 30 wt% Cr iron: M7C3 cores with M23C6 shells, brighter than the core in BSE, 20 to 99 vol% of the eutectic carbide, growing with time and temperature. They also state that irons up to about 28 % Cr showed no significant effect; this alloy has about 26 %. The identification is therefore likely, not shown.

**The idea came from looking at held-out errors, so E16 is post hoc for exactly the fields it is meant to fix. It cannot be a clean test.** It does not replace any earlier result; the starter-only models stay the headline.

## The change

Same images (the 48 starter images, each fold's two training specimens only), folds, seeds, settings, 4000 steps and data stream as the primary outer models. The only change: in BSE training patches (fast and slow), with probability 0.5, a shell is painted on the labelled carbide. SE patches are never painted. No extra image is used.

- **Where:** inside the labelled carbide, from its edge inwards. **The label is not changed.** So the carbide fraction of a patch never changes and the model is not taught to draw larger carbides.
- **How much:** share of the carbide area in the 1024 window turned into shell, f ~ U(0.20, 0.99): the range in the paper, not a measurement on the held-out specimen.
- **Shape:** depth from the edge divided by a smooth random field (uneven thickness, some sides thin); the f-quantile of that ratio is the limit. Small islands can become shell entirely.
- **Brightness:** the shell is raised by t x (matrix median - carbide median) of the same window, t ~ U(0.3, 0.95), by adding a constant so that the image noise stays. Core-to-shell transition softened over about 1 px. If the matrix is not brighter than the carbide, nothing is painted.
- Painting happens on the 1024 normalisation window before the z-score, so the statistics include the shell, as at test time.
- A separate random generator decides the painting; crops, flips and intensity jitter are those of the primary models, sample for sample.

None of these numbers may be changed after an E16 model has been evaluated.

## Runs

Nine outer models (3 folds x seeds 0, 1, 2) into runs_e16/, one at a time, seed 0 first. No inner models. Stop: free disk under 2 GB, or a run crashing twice, or training not done by Wed 16 Dec 12:00 EST.

## Evaluation (once, everything reported whatever it shows)

Inference and tables as for the starter-only models:
1. Single-view errors on the 12 held-out fields, seeds 0 to 2.
2. The E12 rule and the same tau sweep (2.5 pp named).
3. The other microscopes: 189 images, all instruments unseen, as for the starter-only models; E12 on the 35 fast BSE images.
4. Diagnosis on the two Q980_9h_AC Overviews: share of light and dark carbide interior missed, as in the note that led here.
5. Harm check: signed error on AsCast and Q980_0h_WC, where no shell was seen. Painted shells could make the models call matrix near carbides carbide.

**Reading fixed in advance.** "Helped": mean fast BSE error over the 12 fields below 3.09 pp, both Q980_9h_AC Overviews closer to the label (from -4.69 and -4.00 pp), and no other field's three-seed mean error worse by more than 2 pp. Anything else is reported as "mixed" or "did not help".
