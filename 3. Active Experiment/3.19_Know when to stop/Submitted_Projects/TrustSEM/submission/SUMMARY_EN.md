# TrustSEM: Is Another Image Worth Taking?

**Challenge 3.19 "Know when to stop", Machine Learning for Microscopy Hackathon 3** · Code: https://github.com/IEQ369/TrustSEM
This is the Markdown companion of the 2-page PDF (`submission/TrustSEM-summary.pdf`). It carries the same claims plus the earlier findings that did not fit in two pages. Every number is traced in [`FROZEN_NUMBERS.md`](FROZEN_NUMBERS.md); the whole trail, negative results included, is in [`RESEARCH.md`](../RESEARCH.md).

**Answer.** In this dataset, rarely. A pixel forest on the cheap back-scattered (BSE) view estimates the carbide area fraction with **11.82 pp** held-out error against 14.26 pp for the training mean (3 specimens, 12 fields; not independent). The ≈25× costlier view (20–33× by region) lowers the mean by only 0.69 pp, and even an oracle that knew when to buy it would gain 1.0–1.3 pp. We could not predict when it helps: more than 50 stop signals were examined and none was confirmed. A two-mode grey-level threshold rule with no trained classifier (*exploratory*) has lower error than the forest on other imaging conditions and on unseen tiles of the same fields, and fails at 5 kV.

Evidence levels: **confirmatory** = the held-out run (3-fold by specimen, fixed in writing, run once; not independent, because development had already rotated all three specimens). **Exploratory** = everything else (internal bench, other conditions of the same 12 fields, unseen tiles): designed or inspected with the data in view.

## Question and method
How large is the eutectic-carbide area fraction in high-chromium cast iron, and is a ≈25× more expensive view worth
buying? Data: 12 regions from 3 specimens, with approximate carbide masks. In back-scattered electron (BSE) images the
Cr-rich carbides look darker than the iron matrix (lower mean atomic number), but grey levels differ between regions.
A random forest classifies each pixel of the cheap BSE view from 14 multiscale features, each rank-normalized within
its image. **Delivered system:** `fraction` = forest on the cheap view, `accept` = always true, `risk` = forest ambiguity, **not validated as confidence**. We train on two specimens and test on the third.

## Results (confirmatory; fraction error in percentage points, pp; cost is a proxy, dwell × pixels)

| Method (100% coverage) | AsCast | Q980 0h | Q980 9h | Mean | Cost |
|---|---|---|---|---|---|
| Constant (training mean) | 17.91 | 8.33 | 16.53 | 14.26 | 0.42 M |
| **Our forest, cheap view** | 14.85 | 4.53 | 16.07 | **11.82** | 0.42 M |
| Our forest, expensive view | 17.04 | 3.74 | 12.61 | 11.13 | 10.49 M |
| Unsupervised clustering (secondary) | 19.38 | 10.42 | 6.21 | 12.01 | 0.42 M |

Starter baselines (Otsu): always cheap 15.67, always expensive 14.41, random upgrade 14.43, quality gate 15.09,
with abstention 35.33 (accepts 4 of 12). Our expensive-view row counts that view alone; the starter also charges the cheap view first (10.91 M, about 25×, 20–33× by region). The expensive view helps 6 regions and hurts 6 (mean gain 0.69 pp). Only 3 of 12 regions are within 5 pp with either view (all three in Q980 0h), and any constant between 23.5 % and 40 % would have matched or beaten the forest (seen afterwards).

![Figure 1: error, cost and coverage](fig1_error_cost_coverage.png)
*Figure 1. A: held-out error against cost with the starter controls. B, C: internal tests; the grey band is random abstention.*

## Main finding: the number follows the training data more than the image
![Predicted against true carbide fraction](pred_vs_true.png)
*Figure 2. Predicted against true carbide fraction. A: held-out; B: internal; C: with non-rank features (not delivered).*

- Training on one specimen and testing on the others, predictions within a specimen vary only 0.2 times as much as
  the truth (B; 0.5 held-out, A). Held-out Pearson is −0.31 and only 3 of 12 regions are within 5 pp.
- **Why:** rank-normalizing inside each image also removes part of what separates a carbide-rich region from a poor
  one. Removing it makes predictions move, often the wrong way (error 14.0 → 19.1 pp).
- **Adding** non-rank features tracks regions better (C, one seed; over 4 seeds correlation 0.62 instead of 0.25,
  error 12.7) but makes AsCast worse (16.0 → 19.8), so it missed our adoption rule.
- Pixel overlap with the mask (IoU): 0.69 within a specimen, 0.59 across specimens.

## Is a second view worth buying? (exploratory)
On the 277 BSE images of the same 12 fields (136 low/high-dwell pairs), a perfect oracle that picks the better of the two views would gain only **1.03 pp** (forest) and **1.33 pp** (N1, below): a ceiling for these two BSE views and these two estimators only. The high-dwell image is on average slightly worse (forest 12.39 vs 11.88 pp; N1 10.11 vs 9.50), which we do not explain.

| Within 5 pp, 136 pairs (retrospective; uses the labels to choose) | answers |
|---|---|
| Forest, cheap view | 29 |
| N1, cheap view | 59 |
| N1, choosing the view with the labels | 69 |
| Forest or N1 on the cheap view, with the labels | 76 |
| Best of all four outputs, with the labels | 90 |

This is oracle headroom, not a policy: nothing we tried could pick.

## Extra views and confident errors
- **Helpful:** Q980 9h overview, Vilella etch: 14.3 → 9.2 pp. **Harmful:** AsCast overview, Nital etch: 10.0 → 14.5.
- **Confident error:** AsCast detail, Nital etch: predicted 27.6 %, true 62.0 %, risk no higher than the median.

## Can it know when to stop? Not with what we tested
- Rejecting the riskier half: cheap view 12.4 vs 14.0 pp at random (not distinguishable); expensive view 8.2 vs 13.2,
  but mostly by picking the **easy specimen**.
- Two signals looked real inside the internal bench: the ambiguity of model C and, later, the disagreement among the 120 trees (3 of 4 seeds, p < 0.05). Each had its rule written first and was tried on the same 24 images that played no part in choosing it (same specimens, 5 and 20 kV): gains 0.9 pp (**p = 0.22**) and −0.02 pp (**p = 0.53**). **Neither confirmed.**
- Later attempts: the disagreement between the forest and N1 and a ±3 px interval were refuted; an object-level entropy of a U-Net reached p = 0.058 on 24 new images and is inconclusive. More than 50 signals were examined in total, some only as agent reports we did not reproduce and some never run; not all of them had a rule written beforehand.
- Disagreement between views or models, perturbations, predicted shapes and edges, and a quality rule for buying the
  expensive view gave no stable signal.
- Nital images were taken at 0.3 µs dwell and Vilella at 0.5 µs: rejecting Nital gives 11.7 pp (p = 0.11), but etching
  and dwell are confounded.
- **The three decisions, implemented** (`claude_code_decide.py`): accept if the image separates into two
  grey tones, otherwise buy the expensive view, otherwise abstain. Internal: accepts 13 of 24, accepted error 14.3 pp pooled against 13.8 deciding at random (**p = 0.67**); by the official per-specimen average, 13.46 pp with 75 % of the accepted answers wrong. It runs, but it is **experimental and shows no edge over random**.

So our reported measurement accepts everything (9 of 12 held-out answers are off by more than 5 pp) and reports the risk **without claiming it
means confidence**. We do not claim a stopping rule; a real one needs validation on specimens never used in development.

## A two-mode threshold rule (N1): exploratory
The forest's predictions stay close to the mean fraction of its training specimens and follow the image only weakly. N1, proposed by an independent AI agent and reproduced by us, smooths the image, takes the midpoint between the two grey modes of the image itself as threshold and drops objects under 1 000 px. It fits no classifier: from the training specimens it takes only the polarity (carbides darker than the matrix) and a fallback mean.

| Protocol | n | Forest | N1 |
|---|---|---|---|
| Internal bench (24 rows = 12 images twice) | 12 images | 13.96 | 4.85 pooled, with 2 fallback rows (without them 4.20 pooled, 4.26 per-specimen mean) |
| 277 BSE images, same 12 fields | 277 | 12.13 | 9.80 |
| at 5 / 10 / 20 kV (pooled) | 90 / 95 / 92 | 12.1 / 11.5 / 12.7 | 17.8 / 6.5 / 5.5 |
| 114 unseen tiles, 11 fields (training mean 17.84) | 114 | 15.31 | 7.79 (AsCast 12.37) |

- N1 was designed while looking at the 12 images; the 277 images and the 114 tiles are the same fields and are **not independent**.
- On the tiles (protocol written before the run by our account, committed together with the result, run once, no p-values) N1 is lower than the delivered forest in all three specimens and in all 11 fields; the forest stays close to the training mean. This does **not** change the delivered method.
- N1 **fails at 5 kV** (17.8 pp). When it finds no second mode it falls back to the training mean (20 % of the 277 images; 44 % at 5 kV): the fallback only records that no second mode was found; it is not an error detector.
- A fine-tuned MicroNet U-Net reaches 8.12 pp on the internal bench only.
- N1's estimate also depends on voltage: it falls by 4.4 pp from 10 to 20 kV in 85 % of 78 same-field pairs.
- With abstention instead of the fallback, on the cheap view of the 136 pairs: 100 accepted (73.5 %), mean error of the accepted 7.49 pp, 41 of 100 accepted answers off by more than 5 pp. Descriptive and retrospective: abstaining keeps the 59 cheap answers within 5 pp; it is not evidence that the flag recognises segmentation errors.

## Exploratory physics of the imaging conditions (dark-pixel threshold, not our forest)
The full dataset is the **same 12 fields** imaged many times. Median fraction error of counting dark pixels: BSE 10.7,
SE 28.4, InLens 32.1 pp. BSE by voltage: 5 kV 18.9, 10 kV 12.4, **20 kV 5.0** (same field and settings: 20 kV beats 10 kV
in 68% of 92 pairs, only 50% for AsCast). Two different failure modes: etch grooves around carbides (AsCast) and a rough
dark matrix (the two heat-treated Q980 specimens). **Our forest does not share that gain:** applied to all 277 BSE images (91–93 per held-out specimen; trained on 10 kV crops), its mean error is flat across voltage (5 / 10 / 20 kV: 12.1 / 11.5 / 12.7 pp). Specimen bias dominates (median signed error: AsCast −12, Q980 0h +4, Q980 9h +15 pp; predictions span 24–48 % against a true 19–62 %). Voltage helps a threshold, not this classifier; a classifier trained at higher voltage is untested.

![Exploratory physics](fig3_physics.png)
*Figure 3 (exploratory, reference masks used to look). Left: darker tiles hold more carbide, but each image needs its own starting offset (right). Hollow markers: etch grooves (AsCast) and a dark mottled matrix (Q980 0h).*

## Limitations
Three specimens and 12 fields: every gap is descriptive. The official crop over-represents carbide in AsCast (45.4 % against 32.4 % over the full frame), and a pixel is 74 nm in Overview but 13.5 nm in Detail, so pixel filters are not physically equal. Most written rules entered git together with their results; only the held-out rule is verifiably prior. The final held-out run was used once and **not repeated**.

## Effort, reproduction, credits
85 logged test-bench runs up to the held-out evaluation (82 internal, 3 held-out) plus later internal checks; the delivered method had 10 internal runs, above
our own limit of 5. With 12 regions, an isolated good result may be luck. Reproduce: `benchmark/reproduce.py`
(table, error–cost plot), `benchmark/figure_prediction.py` and `benchmark/diagnostic_decide.py` (decisions).
**Team:** Isai Espinoza (IEQ369; coordination, method, evaluation), Saul Cordova (SaulCr0c0; check of evaluation and plots, notebook) and Erika Chino (ErikaCA99; data and image inspection); Universidad Mayor de San Simón (UMSS), Cochabamba, Bolivia. Supervising researcher: Willy Menacho (ICMAB-CSIC, Barcelona), who also reviewed the repository (issue #1). Built with AI
assistants: Claude Code and Claude Fable; candidates or reviews from OpenAI, Xiaomi MiMo, DeepSeek, NVIDIA and Google
models. **Data:** HCCI SEM dataset, Bachmann, Stiefel, Müller and Mücklich, Zenodo 21931379, CC BY 4.0.
