# Negative results — Challenge 3.19

What did not work is part of the evidence. Each item below was tested
under the same leave-one-specimen-out protocol unless stated otherwise.

## 1. Small CPU U-Net did not beat classical
A small U-Net (base width 12, ~0.27M parameters, SE-low + BSE-low,
LOSO, 2 seeds) reached 9.33 pp seed-mean / 8.86 pp ensemble MAE —
worse than classical 3-class Otsu at 7.54 pp. It collapsed on
Q980_0h_WC (9.71–11.64 pp vs classical 4.12 pp) with large seed
variance, despite respectable IoU (~0.68) / Dice (~0.80): good-looking
masks do not guarantee a good area fraction. Lesson: model capacity
and training scale mattered; the bigger GPU U-Net (6.18 pp) was
needed before AI beat classical.

## 2. Simple model averaging did not help
Averaging predicted fractions from µSAM, U-Net and classical gave
5.62–5.70 pp — worse than µSAM alone (5.40 pp). A 25% AI / 75%
classical blend in the small-U-Net experiment was likewise negligible
(7.50 pp) and selection-prone. Pixel-level fusion (hybrid, 5.11 pp)
worked where fraction averaging did not, because the branches are
complementary per-pixel, not per-region.

## 3. Post-hoc affine bias correction did not transfer
Fitting an affine correction (predicted → true fraction) on the other
specimens and applying it to the held-out specimen made every method
much worse (e.g. synthetic hybrid 5.07 → 8.73 pp). Signed bias flips
by specimen (AsCast strongly under-estimated, Q980 specimens slightly
over-estimated), so a correction learned elsewhere points the wrong
way. Calibration does not transfer across specimens — the same failure
that breaks stopping rules.

## 4. Calibrated stopping failed at every stage
Uncertainty scores rank errors (Spearman up to ~0.78 for U-Net seed
disagreement; 0.61 ambiguous mass in the final model), but thresholds
calibrated on other specimens do not transfer:
- U-Net: LOSO-calibrated acceptance wrong-stop rate 1.00.
- µSAM: best rule 10/12 accepted, 0.40 wrong-stop.
- Hybrid: best rule 10/12 accepted, 5.45 pp, 0.40 wrong-stop.
- Synthetic-pretrained: best rule 10/12, 5.24 pp, 0.40 wrong-stop.
- Final mixed-synthetic: best rule 10/12, 4.83 pp, 0.40 wrong-stop.
The only zero-wrong-stop held-out policy is the conservative classical
one, which accepts just 1/12 regions (3.19 pp). Ranking risk is not
calibrated trust.

## 5. Buying expensive views did not help
Always acquiring all four views costs 21.81 µs·Mpx (~26× the cheap
pair) yet errors 13.03 pp with the starter estimator — worse than
every cheap-view method from classical onwards. High dwell does not
fix a wrong estimator or specimen shift, which is why the policy
never buys high-dwell views.

## 6. Texture regression and shrinkage corrections
Texture-feature logistic regression (LOSO) reached only 15.6–17.1 pp.
Regularised affine/shrinkage correction of classical estimates gave
no gain over the training mean. Nested LOSO selection of the classical
estimator would even pick the wrong view (BSE 3-class) when AsCast is
held out and fail at ~33.6 pp — a warning about selection bias on
12 regions, stated openly in the README.
