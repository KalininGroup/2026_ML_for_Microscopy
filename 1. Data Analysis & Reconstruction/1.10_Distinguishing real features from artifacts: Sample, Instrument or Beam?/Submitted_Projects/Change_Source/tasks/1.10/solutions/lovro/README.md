# TEM-view challenge 5: sample, instrument or beam?

**Submission:** `predictions.csv` (60 test cases). **Diagnostics:** `diagnostics.csv` for all 90 cases. It gives the
origin, a `sure` / `not sure` flag, the **kind of artefact**, the **onset frame** and the numbers behind each decision.
**Run:** `python classify.py` (about 1 minute on a laptop, no training).

## Result

| | dev (30 labelled), official formula | test |
|---|---|---|
| public baseline | 51.2 (50.0 all, 52.4 contested) | 50.2 (README) |
| **ours** | **100** (30/30) | predicted 20 beam / 18 instrument / 22 sample; 4 cases flagged "not sure" |

The dev result is **in sample**: the thresholds were chosen by looking at the dev cases, so 100 is optimistic. The
classes are balanced (README), so the test should hold 20 of each. Our 18 instrument / 22 sample split therefore means
at least two instrument cases are called "sample". The two likeliest are the graphene cases flagged "not sure"
(019, 037, below). With those two wrong the test score would be **93.5**; with all four "not sure" cases wrong, 91.8.

examples `c5_examples.png` (not in this checkout)

## Method: three questions a microscopist asks, in this order

**1. Could the beam have done this to this material? (physics + the logged conditions, no image needed)**
* graphene at **200 kV is above the knock-on threshold (~86 kV)** and is damaged; at 80 kV it is not;
* apoferritin in vitreous ice: the series dose is 10 s × dose rate. **Above ~12 e/Å²** (critical dose 10–20 e/Å²) the
  specimen changes;
* UiO-66 (MOF) is radiolysis-sensitive at any dose (the README confirms it only occurs as beam). Au, Si and SrTiO₃ are
  stable at these doses.

This rule selects exactly 30 cases, one balanced class. On dev it calls all 10 beam cases beam and none of the 20 others.
It is "knowing your materials", which the README calls fair.

**2. Does something in the image not follow the specimen? (instrument)** Every frame is registered to the **logged
stage moves** (sub-pixel Fourier shift). Then:
* **unlogged drift:** in some step, the best match between frames lies further from the logged position than the stage
  readout allows. The readout error is 0.02 nm per frame, so 3.4 σ of a frame pair is **0.095 nm**. The best match
  must also beat the logged position by ≥ 0.1 in correlation. The correlation map is upsampled ×4, so a
  **lattice-equivalent peak** (STO, Si, Au) does not count as drift. This was the baseline's main false alarm.
* **detector defect:** a column whose residual (frame − specimen moved by the stage) stays fixed **in detector
  coordinates** (z > 12). The specimen moves under it; the defect does not.
* **knob step (focus or astigmatism):** one step changes the power spectrum of the common field of view ≥ 6× more than
  any other step. Or one step changes the registered image (χ² against Poisson noise) ≥ 4× more than the median step
  and ≥ 2× the next largest. A dose effect keeps changing; a knob changes once.
  *Apoferritin:* the step from frame 1 to 2 changes the spectrum in **every** apoferritin series of the set (sample,
  instrument and beam alike), so it is excluded for this specimen. It looks like a property of how the series were made.

**3. Otherwise: sample.**

Each threshold sits in a wide gap between the dev classes:

| criterion | instrument cases it fires on (dev) | largest value in a dev sample case |
|---|---|---|
| unlogged-drift correlation gain | 0.35–0.93 | 0.01 |
| detector column z | 21, 132 | 5.3 |
| spectrum step ratio | 7.5–202 | 2.6 (bio, step 1→2 excluded) |
| image step ratio, single step | 4.8–16 (and ≥ 2× the next step) | 2.6 |

## Where we can't tell (`sure` column)

A case is "not sure" when its deciding margin (largest feature ÷ threshold) is between 0.7 and 1.4, or when it has a jump
just inside the stage-readout tolerance. On test that is 4 cases:
* **019, 037 (graphene, called sample):** a 0.08 nm jump in the first or last pair of frames. A single frame's
  readout error looks the same as a real drift there, because only one pair sees it. Drift that is real but this small
  stays below 3.4 σ of the stage log.
* **000 (Si, called sample)** and **010 (Si, called instrument):** an image step ratio of 3.7 and a drift correlation gain of 0.136.

## How little data decides a case

| frames used | dev | test agreement with 5 frames |
|---|---|---|
| 3 | 22/30 | 51/60 |
| 4 | 28/30 (misses two apoferritin knob steps between frames 3 and 4) | 58/60 |
| 5 | 30/30 | – |

The instrument events start anywhere from the first to the last step (onsets of the 28 instrument calls: frame 1: 6,
2: 8, 3: 6, 4: 4, from the start: 4). So **all five frames are needed** for instrument. Beam needs no image at all,
given the material, kV and dose rate.

**Kinds of artefact found** (bonus), over all 90 cases: drift not in the stage log 14, focus/astigmatism step 7,
detector column defect 4, single-step image change 3.

## Caveats

* The beam rule leans on the material list and the logged dose. Here the generator ties each damage mechanism to its
  physical regime, so the rule works. On a real microscope, drift and contamination would need the image tests too.
* The dev set is tiny (20 non-beam cases), so the thresholds rest on the large gaps in the table above, not on fitted
  weights.

## Files

`classify.py` (rules, predictions, diagnostics) · `feat2.py` (loading, beam rule) · `feat3.py` (spectrum steps,
detector residuals) · `feat5.py` (pairwise registration with the lattice-safe drift test and χ²) · `feats.py`
(polar power spectrum) · `pairs.py`, `feat4.py` (earlier versions) · `baseline.py` (copy of the public baseline).

## Same 30 labelled series: my thresholds, H2 and Guard, with tuned decisions marked

`python compare_rules.py` writes `compare_dev.csv`, one row per dev series. Guard's per-case calls are not saved
anywhere. They were rebuilt from the nine error IDs in review 1.10-r3, trying every wrong label. Exactly one
assignment reproduces Guard's recorded 65.908. H2's per-case calls cannot be rebuilt uniquely (12 assignments fit its
confusion matrix and 57.971), so H2 is shown only as a total.

| Rule | Final (official formula) | Hits | Tuned on these labels? |
|---|---:|---:|---|
| Original baseline | 51.2 | 17/30 | no |
| H2 material rule | 58.0 | 20/30 | no |
| Guard | 65.9 | 21/30 | no |
| **mine, thresholds fitted on all 30** | 100 | 30/30 | **yes: in sample** |
| **mine, leave one out** | **90.7** | **27/30** | no: each case scored with thresholds fitted on the other 29 |

Leave one out refits each image threshold from the other 29 series. Each threshold sits at the geometric middle of
the gap between the largest value in a non-instrument series and the smallest value among the instrument series that
only this criterion catches. The beam rule is physics with no fitted threshold, so it is kept. The three losses are
artefacts with only one or two dev examples:
* **017 (STO, detector column):** the only dev series that needs the detector test, so without it the test can't be
  set at all.
* **045 (Au, single-step image change):** the only series that needs the χ² step test.
* **055 (ice, focus step):** one of two that need the spectrum test (with 079). Without it, the threshold set midway
  to 079's 33.8 is 9.0, above 055's 8.5.

None of the 20 sample or beam calls flips. All nine of Guard's errors are right in both of my versions:
* Guard calls 4 samples and 1 beam series "instrument" (004, 009, 060, 070; 051).
* Guard calls 2 samples and 2 instrument series "beam" (031, 085; 055, 079).

Two choices were made after looking at dev, and leave one out doesn't test them:
* excluding the apoferritin 1→2 step;
* the 12 e/Å² ice dose limit, which comes from the 10–20 e/Å² critical-dose literature but was placed by looking at
  dev.

So 90.7 is an upper estimate of the out-of-sample score, still well above Guard's 65.9.
