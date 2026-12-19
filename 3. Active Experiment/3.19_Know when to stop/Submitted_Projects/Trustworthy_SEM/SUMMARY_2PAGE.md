# Know when to stop: trustworthy carbide measurement from cheap SEM views

**Ali Yar — Ulster University, United Kingdom**

**Microscopy Hackathon 3, Challenge 3.19**

**Video:** [https://youtu.be/QztDp78yIGk]

**Code:** [https://github.com/Aliyar897/microscopy-hackathon-3-19-know-when-to-stop/]

## Summary

Challenge 3.19 asks a practical autonomous-microscopy question: from fast, low-cost scanning electron microscope (SEM) views, can we estimate the eutectic-carbide area fraction in high-chromium cast iron accurately enough to know when to stop imaging, when to request another view, and when to flag a region as unreliable? The dataset contains 12 registered regions from three specimens (AsCast, Q980_0h_WC and Q980_9h_AC), each imaged with secondary-electron (SE) and backscattered-electron (BSE) detectors at low and high dwell. I evaluated every method by leave-one-specimen-out validation, so each test specimen was completely unseen during training or calibration.

My central finding is that the main gain comes from fixing the estimator, not from buying more expensive images. Using only the two cheap low-dwell views (SE-low + BSE-low, mean imaging cost 0.84 µs·Mpx, versus 21.81 for all four views), I reduced mean absolute fraction error from the starter's 15.67 percentage points (pp) to **4.58 pp** — a 71% reduction — with 7 of 12 regions within the 5 pp tolerance.

**15.67 → 7.54 → 6.18 → 5.40 → 5.11 → 5.07 → 4.58 pp**

## Method

**Classical baseline.** Binary thresholding fails because this material contains more than two phases, so carbide, intermediate phase and matrix brightness ranges overlap. A three-class multi-Otsu split of the low-dwell SE image, taking the darkest class as carbide, has no fitted parameters and halves the error to 7.54 pp. SE/BSE disagreement also provides a simple uncertainty signal and a conservative accept/flag policy.

**AI estimators.** I then tested a sequence of models on the same cheap input pair: a U-Net ensemble (6.18 pp); a fine-tuned µSAM encoder with a learned semantic head and no prompts (5.40 pp); a jointly trained U-Net + µSAM fusion hybrid, where the specialist U-Net identifies carbide texture and µSAM contributes pretrained boundary features (5.11 pp); synthetic SEM pretraining (5.07 pp); and the final model below. No prompts or information from held-out expert masks were used.

**Synthetic data.** Because only 12 real regions are available and one specimen (AsCast) has much weaker SE contrast, I built a physics-informed synthetic SEM generator. It first generates a known carbide mask (mostly 50–68% carbide, including lamellar colonies and an intermediate phase), then renders SE and BSE views from the same mask: SE contrast is frequently weak or reversed, because SE contrast reflects etch relief rather than composition, while BSE contrast is stronger and never reversed. Texture, blur, noise, shading and SE/BSE misregistration are randomised. The generator uses broad fixed domain randomisation, identical in every fold, with no real held-out appearance, so there is no leakage path.

**Final model.** The final entry is a four-seed U-Net + µSAM hybrid trained with synthetic and real examples mixed throughout (real : synthetic steps 2 : 1), followed by a short real-only finish, with rotation/flip test-time augmentation. Its endpoint and success criteria — beat 5.07 pp, improve AsCast, no specimen collapse — were declared before the run and were met.

## Results

| Method | MAE (pp) | Within 5 pp |
|---|---:|---:|
| Starter binary Otsu | 15.67 | 3/12 |
| Classical SE 3-class Otsu | 7.54 | 6/12 |
| U-Net ensemble (2 seeds) | 6.18 | 6/12 |
| µSAM ensemble (2 seeds, no prompts) | 5.40 | 7/12 |
| Hybrid U-Net + µSAM (2 seeds) | 5.11 | 7/12 |
| Synthetic-pretrained hybrid (2 seeds) | 5.07 | 7/12 |
| **Final mixed-synthetic hybrid (4 seeds)** | **4.58** | **7/12** |

Final seed errors were 4.59, 4.08, 4.44 and 5.45 pp; mean IoU was 0.799 and Dice 0.885. Per specimen, the final model achieves AsCast 9.57 pp (improved from 10.39 pp), Q980_0h_WC 2.22 pp and Q980_9h_AC 1.96 pp. Buying all four views with the starter estimator still errors by 13.03 pp at about 26 times the imaging cost, so extra dwell does not substitute for a better estimator.

## Uncertainty and knowing when to stop

Uncertainty signals rank risky regions reasonably well: ambiguous-pixel mass has Spearman correlation 0.61 with final-model error, and seed probability standard deviation 0.52. However, a stopping threshold calibrated on other specimens does not transfer safely to a new specimen. The best final-model leave-one-specimen-out calibrated rule accepts 10 of 12 regions at 4.83 pp accepted MAE, but its wrong-stop rate is 0.40. I therefore do not claim that stopping is solved. The conservative held-out stopping claim remains the classical calibrated policy, which accepts only 1 of 12 regions, at 3.19 pp, with zero wrong stops. The key scientific lesson is that ranking risk is not the same as calibrated trust, especially under specimen shift.

## Limitations

Only 12 regions from three specimens are available, so results are fragile and estimator choices made during the hackathon carry selection bias, even though each AI experiment used a predeclared endpoint. AsCast remains weak at 9.57 pp and is systematically under-estimated; the classical method is still better there (8.02 pp). Synthetic images are a domain-randomisation prior, not real microstructure. Negative results — a small U-Net that did not beat classical, simple model averaging, affine bias correction (8.73 pp) and repeated calibrated-stopping failures — are documented in the repository.

## Reproducibility and disclosure

The repository contains notebooks and code for every stage, per-region result files, summary JSON, figures, decision traces and the negative-results appendix. Classical results reproduce exactly; GPU AI runs are seed-variable and all seeds are reported. No raw dataset or model weights are redistributed. Dataset: Bachmann et al., Zenodo 21931379 (CC BY 4.0). µSAM and SAM are cited in the repository.


