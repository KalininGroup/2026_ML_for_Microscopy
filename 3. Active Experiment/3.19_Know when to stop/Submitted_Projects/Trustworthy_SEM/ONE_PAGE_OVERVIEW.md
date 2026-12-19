# Know when to stop — Challenge 3.19, Microscopy Hackathon 3

**Question.** From cheap SEM views, estimate eutectic-carbide area fraction
in high-chromium cast iron — and know when the measurement is trustworthy
enough to stop imaging. 12 regions, 3 specimens, SE/BSE × low/high dwell,
evaluated leave-one-specimen-out (LOSO), so every test specimen is unseen.

**Finding: fix the estimator, not the image budget.** Binary thresholding
fails because the material has more than two phases. A 3-class multi-Otsu
split on the cheap low-dwell SE view (darkest class = carbide, no fitted
parameters) halves the starter error. AI models on the same two cheap
views improve it step by step — U-Net, fine-tuned µSAM (no prompts, no
held-out-mask information), a jointly trained U-Net + µSAM fusion hybrid,
synthetic SEM pretraining, and finally mixed synthetic+real training with
a harder synthetic distribution, 4 seeds and rotation test-time
augmentation. All at mean imaging cost 0.84 µs·Mpx, versus 21.81 for
buying all four views (which still errors 13.03 pp).

**15.67 → 7.54 → 6.18 → 5.40 → 5.11 → 5.07 → 4.58 pp**

| Method | Error (MAE, pp) | Within 5 pp |
|---|---:|---:|
| Starter (binary Otsu, low views) | 15.67 | 3/12 |
| Classical SE 3-class Otsu | 7.54 | 6/12 |
| U-Net ensemble (2 seeds, LOSO) | 6.18 | 6/12 |
| µSAM ensemble (2 seeds, LOSO, no prompts) | 5.40 | 7/12 |
| Hybrid U-Net + µSAM ensemble (2 seeds, LOSO) | 5.11 | 7/12 |
| Synthetic-pretrained hybrid ensemble (2 seeds, LOSO) | 5.07 | 7/12 |
| **Final mixed-synthetic hybrid ensemble (4 seeds, LOSO)** | **4.58** | **7/12** |

Final seeds 4.59 / 4.08 / 4.44 / 5.45 pp; soft-fraction endpoint and
success criteria (beat 5.07, improve AsCast, no collapse) were
predeclared and met. Mean IoU 0.799, Dice 0.885. The synthetic generator
uses broad fixed domain randomisation — mostly 50–68% carbide, frequently
weak/reversed SE contrast, stronger never-reversed BSE contrast,
intermediate phase, texture/noise/blur/misregistration — identical every
fold with no real held-out appearance, so no leakage path. Synthetic
examples are mixed with real ones throughout training, then a short
real-only finish.

**Where it wins and loses (per specimen, pp).** Final run: AsCast 9.57
(improved from 10.39), Q980_0h_WC 2.22 (from 2.88), Q980_9h_AC 1.96
(unchanged). AsCast remains weak (classical 8.02) and systematically
under-estimated; worst region AsCast_Detail_Nital 14.90 pp. Specimen
shift remains the main weakness.

**Knowing when to stop — the honest part.** Uncertainty signals rank
errors reasonably (ambiguous mass Spearman 0.61; seed probability std
0.52), but a stopping threshold calibrated on other specimens does not
transfer safely. Best final-model LOSO-calibrated rule: seed probability
std accepts 10/12 at 4.83 pp accepted MAE but 0.40 wrong-stop; entropy /
ambiguous mass 8/12 at 5.76 pp, 0.50 wrong-stop. Stopping is not solved.
Our held-out stopping claim remains the conservative classical calibrated
policy: accepts 1/12 regions at 3.19 pp with zero wrong-stops. Ranking
risk is not calibrated trust — that gap, across specimens, is the open
problem this entry exposes.

**Caveats.** 12 regions only; estimator choices were exploratory
(selection bias), with each AI endpoint predeclared within its experiment.
Synthetic data are a domain-randomisation prior, not real microstructure.
Negative results (small U-Net, simple averaging, affine bias correction,
calibrated-stopping failures) are in `NEGATIVE_RESULTS.md`.

**Reproduce.** Notebooks + per-region results + decision traces in the
repository; classical results reproduce exactly in Colab, AI runs are
seed-variable on GPU. µSAM/SAM cited; code developed with AI assistance,
methods and caveats stated openly (disclosure rule to confirm).
