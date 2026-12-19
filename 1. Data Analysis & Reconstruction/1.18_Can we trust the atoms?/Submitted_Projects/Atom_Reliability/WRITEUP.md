# Can we trust the atoms? Full report
*Annex to [SUMMARY.md](SUMMARY.md).*

*Section 6 comes from the single final evaluation, run once with the method frozen.*

## 1. The question
Electron microscope images of atoms are noisy. A program can clean them, but a clean image is not proof. While cleaning, it can lose a faint column, move one, or draw one that was never there. So we ask: **does cleaning improve the measured positions, and can we tell when it fails?**

Here, "atom" means a **projected atomic column**: in HAADF-STEM a bright spot can hold several atoms along the beam, and its brightness grows with both the number of atoms and their atomic number.

## 2. What we found
1. **Cleaning helps when there is noise, and the gain grows with the noise.** On the challenge validation images, the same official finder goes from F1 0.830 (raw) and 0.960 (Gaussian blur) to **0.992** after AtomDuo, and the position error drops from 0.459 to **0.273 px**. Both improve at once: the gain does not come from dropping difficult columns.
2. **A good score on easy synthetic images does not carry over.** The published U-Net ties with us on the challenge images (0.992), but with noise that looks like the real one it drops to 0.754, against 0.975 for AtomDuo. On the cleanest real series a plain Gaussian blur still wins (0.976 against 0.957).
3. **Training against repainting works.** When we erase a column in a real image, a single cleaning network draws it back 63 % of the time; AtomDuo, 12 %; the Gaussian blur, 18 %.
4. **We can flag most invented columns on synthetic images, far fewer on real ones.** Our per-atom confidence separates invented from real columns with AUC 0.991 on synthetic validation (official confidence: 0.780). On unlabelled real series it drops to 0.72–0.96, close to the official one.

## 3. A clue in the noise
In the authors' real series, each noisy pixel resembles the one **next to it** (correlation about 0.5 in the two noisier series, 0.34 in the cleaner one) but not the one **below it** (0.00 to 0.11). In the synthetic images there is no such trace (0.03 in both directions). This fits a probe that scans line by line; we could not confirm the cause, because we have no detector data.

It matters: methods that look for repeated patterns mistake this horizontal trace for structure. We trained with it, and with even grain in half of the images, so that the networks handle both.

## 4. Method: AtomDuo
```
raw image -> AtomDuo (two networks, averaged) -> official atom finder (unmodified) -> checks on the RAW image -> green / red
```
- **Two networks, one image.** Both are small Restormers (3.0 M parameters each) that see the same raw image. One returns the **cleaned image**; the other returns a **heatmap** with one identical spot per column, as in pose estimation (it is not a segmentation and gives no coordinates). We normalise both outputs and average them, like mixing two renders at 50 %. The official finder then locates the peaks with sub-pixel centroids.
- **Common training recipe.** 6000 of the 10 000 `training` images (the least noisy, used as clean targets), with fresh simulated noise at every step: Poisson counting with a random dose of **1.5 to 150 counts per unit intensity per pixel** (log-uniform), read noise, background grain and the horizontal scan trace measured on real series. The dose is **not calibrated in e⁻/Å²**. Loss: similarity to the clean image plus penalties for lost, invented and moved columns, and a small **lacunarity** term (how evenly gaps are spread), proposed by José Omar Arzabe Maure. Columns were removed and moved on purpose. 8000 steps.
- **Extra step against repainting.** Both networks were then fine-tuned on **unlabelled real frames** (`in_situ` frames 0–109, `grain_boundary` frames 0–15): we erase a column by hand, down to the local background, and penalise the network if it draws it back. No reference coordinates are used.
- **Finder and evaluator.** The official ones, unmodified, default settings, 2 px matching.
- **Raw-image support (`z`).** How much brighter the spot is than its surroundings **in the raw image**, divided by what noise alone would produce. The network output is not used, so it cannot vouch for itself.
- **Confidence (`p`).** Boosted decision trees combine 20 signals into one value per atom: `z`, agreement with two simple filters, stability when a little noise is added and the image cleaned again, detection with only half of the rows, local lacunarity, distance to neighbours, the official prominence-based confidence, and image-level noise measures. Trained on synthetic scenes, where the answer is known, in 4 groups of scenes. The image confidence is the average of `p`.
- **Green or red.** Green needs p ≥ 0.9 **and** z ≥ 1. z ≥ 1 is a **screening threshold**, not a Rose detectability criterion (k ≈ 3–5); because z is measured where the network put the column, it is biased upwards. **No atom is ever deleted.**
- **Cost.** 0.41 s per image on a GPU (NVIDIA A10G), on the 128 × 128 validation images, including all checks.

## 5. Results on validation
### Same finder, three inputs
`ladder` validation: 1152 synthetic images, 96 scenes × 12 noise levels. Intervals resample whole scenes. **These images were also used to choose the method**, so they are not an untouched test.

| Input to the finder | F1 | 95 % interval | Position error | Invented | Missed | Images with F1 < 0.8 |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0.830 | 0.807 to 0.850 | 0.737 px | 21 836 | 4899 | 307 |
| Gaussian blur (official) | 0.960 | 0.950 to 0.968 | 0.459 px | 716 | 4775 | 21 |
| **AtomDuo** | **0.992** | 0.988 to 0.996 | **0.273 px** | **386** | **721** | **7** |
| *U-Net by the dataset authors, with its own finder* | *0.992* | | *0.276 px* | *314* | *754* | |

Gain over Gaussian: **+0.032 (0.026 to 0.039)**.

**Compared column by column with Gaussian**, AtomDuo recovers 4117 columns and loses 63. On the 65 134 found by both, the error falls from 0.458 to 0.258 px.

![F1 and error by noise level](figures/f1_error_by_noise.png)

**By noise level** (`validation_results/table_by_noise.csv`): with the least noise AtomDuo is already slightly better than both baselines (F1 0.998, 0.148 px, against 0.978 and 0.165 px for Gaussian). With the most noise the gap is largest (0.950 and 0.455 px, against 0.880 and 0.838 px).

### Does the network matter? Same recipe, only the network changes
Same data, same recipe, same output (a cleaned image), same finder. `ladder` validation:

| Network | F1 | Error px | F1, realistic noise | F1, real `in_situ` |
|---|---:|---:|---:|---:|
| Restormer (2 seeds) | 0.988 / 0.989 | 0.316 / 0.306 | 0.975 / 0.973 | 0.669 / 0.651 |
| KBNet | 0.988 | 0.329 | 0.965 | 0.567 |
| ResUNet (2 seeds) | 0.986 / 0.985 | 0.313 / 0.313 | 0.973 / 0.972 | 0.616 / 0.613 |
| NAFNet | 0.986 | 0.319 | 0.965 | 0.486 |
| U-Net | 0.977 | 0.332 | 0.961 | 0.572 |
| MambaIR | 0.970 | 0.318 | 0.967 | 0.621 |

On synthetic images the networks are almost tied: **the recipe mattered more than the network** (the same ResUNet trained only on challenge pairs reaches 0.344 on `in_situ`; with our recipe, 0.616). On the noisy real series Restormer leads, which is why AtomDuo uses it.

### Beyond the challenge images
| F1 | Gaussian | Authors' U-Net | AtomSegNet | Restormer alone | **AtomDuo** |
|---|---:|---:|---:|---:|---:|
| Realistic noise, added by us | 0.709 | 0.754 | 0.840 | **0.975** | **0.975** |
| Real series, noisiest (`in_situ`) | 0.310 | 0.320 | 0.374 | 0.669 | **0.687** † |
| Real series, noisy (`particle_1`) | 0.873 | 0.911 | 0.918 | **0.937** | 0.933 |
| Real series, cleanest (`grain_boundary`) | **0.976** | 0.943 | 0.943 | 0.949 | 0.957 † |
| Erased columns drawn again (`particle_1`) | 18 % | not measured | not measured | 63 % | **12 %** |

† AtomDuo saw other frames of these two series, without labels, in its extra step.

Erased-column rates for all 15 main models: `validation_results/erased_columns_bench.csv` (see `ERASED_COLUMNS.md` there).

Warnings. The realistic noise is ours and resembles our training noise, **which favours us**. The real series have no labels: the reference is the official finder on the average of neighbouring frames, so it is approximate. `particle_1` is the series closest to the ten experimental images; we never trained on it. The erased-column test removes a **whole projected column** down to the background, so it measures whether the method **invents a column**. A single vacancy inside a column of *n* atoms changes the HAADF intensity by only about 1/*n* (and depends on depth, because of channelling); this test does not measure that.

### Does the fractal idea help?
We tested two training terms proposed by José Omar Arzabe Maure on NAFNet, with two seeds each. With realistic noise, F1 rises by 0.011 with lacunarity (0.006 to 0.017) and by 0.012 with fractal dimension (0.004 to 0.020). Using both adds nothing more. We kept lacunarity in the common recipe.

As a **flag**, lacunarity depends on the scale. With a 25 px window, filling an erased column lowers the local lacunarity in 95–100 % of cases, as the theory predicts (the region becomes more uniform). With a 3 px window the effect reverses, and on BiFeO3 it inverts. At small scale, invented columns are better told apart by their lower brightness (0.44 against 1.01 for real ones). Lacunarity therefore enters the confidence as 3 of its 20 signals, not as a rule.

### Can we tell when it fails?
Numbers from scenes **left out** when the confidence was trained (four rotating groups). The rule was fixed beforehand.

**Single atoms.** AUC: probability that a random invented column is ranked as more doubtful than a random real one (1 is perfect, 0.5 is chance).

| Images | AUC, official confidence | **AUC, ours** | Invented columns marked red |
|---|---:|---:|---:|
| Synthetic, challenge noise | 0.780 | **0.991** | 91 % |
| Synthetic, realistic noise | 0.809 | **0.990** | 91 % |
| Real series `in_situ` | 0.702 | **0.726** | 58 % |
| Real series `particle_1` | **0.738** | 0.721 | 24 % |
| Real series `grain_boundary` | **0.966** | 0.960 | 28 % |
| Real BiFeO3, as recorded | **0.919** | 0.684 | |

- **Read "green" against the base rate.** Overall precision is already 99.45 %, so "green atoms are correct" says little on its own. What matters is the concentration: in the validation rehearsal, 0.03 % of green atoms are wrong, against 20 % of red ones, about **36 times** the base error rate (`validation_results/table_flags.csv`; the final confidence saw these scenes, so this is an upper bound).
- **Erased columns** (288 synthetic tests): AtomDuo redraws 43; only 2 stay green (`validation_results/erased_columns_flags.csv`).
- **It works much better on synthetic images than on real ones.** On the real series the confidence is not clearly better than the official one, and on BiFeO3 it is worse. Adding the two does not fix it, and training the trees with real series too gave no stable gain. Part of the drop may be the reference itself: in the real series a "false" column is one missing from the average of neighbouring frames. **A small blind human review is consistent with this, but does not prove it.** Five team members (two from physics and chemistry) judged 40 columns from the real series without knowing which were which: 28 that the reference calls false but AtomDuo keeps green, and 12 that the reference accepts. For the 28 "false" columns the majority answer was "there is an atom" in 20 cases, "there is an atom nearby, but shifted" in 5 and a tie in 3; no case had a majority for "no atom", and only 5 % of all answers were "no atom" (2 % for the controls). However, the reviewers accepted the controls almost as often (90 % against 79 %), their agreement was low (Fleiss κ = 0.18), and we included no empty positions as negative controls. The reviewer who separated best, a member who built the method but did not know the key, called 4 of the 28 "no atom" and 10 "shifted", and none of the controls "no atom". The review therefore suggests that the automatic reference of the real series is not a reliable judge of single columns, and that some of AtomDuo's disagreements are shifted positions rather than inventions; it does not show that AtomDuo is right.
- **On real images p is too optimistic**: it is a ranking, not a probability.
- **Red means "look at it", not "false".** Most red atoms are real. Deleting them would remove faint but real columns (in BiFeO3 with added noise, deleting atoms with z below 1 lowered F1 from 0.746 to 0.665). That is why we only mark.
- **Missed columns get no warning.** We can only mark what was detected, and missed columns are the most common error.

**Whole images.** A failure is F1 below 0.8. *Reliable yield* counts accepted good images over **all** images. Rehearsal on all 1152 validation images (`validation_results/table_coverage.csv`):

| Images kept | Gaussian, official confidence: failures / yield | **AtomDuo, our confidence: failures / yield** |
|---:|---:|---:|
| 25 % | 6.6 % / 23.4 % | **0 %** / 25.0 % |
| 50 % | 3.3 % / 48.4 % | **0 %** / 50.0 % |
| 75 % | 2.3 % / 73.3 % | **0 %** / 75.0 % |
| 100 % | 1.8 % / 98.2 % | 0.6 % / 99.4 % |

On left-out scenes the order holds (no failure at 75 % coverage), but failures are few (5 of 480 and 15 of 575 images): **0 of 360 accepted** means at most about 0.8 % at 95 % confidence (rule of three), not 0 %.

## 6. Final evaluation, run once
### Detection and position (all images)
| F1 / error in px | Raw | Gaussian | **AtomDuo** | Authors' U-Net |
|---|---:|---:|---:|---:|
| Synthetic test, 4848 images | 0.829 / 0.738 | 0.956 / 0.461 | 0.992 / 0.275 | **0.993** / 0.279 |
| 10 experimental images | 0.944 / 0.410 | 0.927 / 0.261 | 0.964 / 0.210 | 0.963 / 0.170 |
| Wei, 94 images | 0.286 / 0.993 | 0.583 / 0.762 | 0.858 / 0.466 | not measured |

The U-Net uses its own finder, so that column compares whole systems, not only cleaning.

On the ten experimental images, blurring **lowers** F1 from 0.944 to 0.927 and also lowers the error. Both numbers must be read together.

**Reading the final results**
- **Synthetic test:** the same F1 and error as on validation (0.992 and 0.275 px against 0.992 and 0.273 px), so choosing the method on validation did not inflate it. Gain over Gaussian +0.036 (0.033 to 0.039).
- **Ten experimental images:** AtomDuo is the only input that improves **both** numbers over the raw image and the blur: F1 0.964 (0.951 to 0.975) and 0.210 px, against 0.944 / 0.410 px raw and 0.927 / 0.261 px blurred. Missed columns drop from 51 to 6, and invented ones do not rise (51 → 46). It ties with the authors' U-Net in F1 (0.963), which places columns more precisely (0.170 px) with its own finder.
- **Most "invented" columns on the experimental images lie on the image border** (see the figure in section 7): columns cut by the frame, which the reference does not annotate. The raw image supports them, so they stay green. We apply no border rule, because that would be tuning on the test images.
- **Wei (94 images, other materials and microscopes):** F1 0.583 → 0.858 and median error 0.0102 → 0.0064 nm against the blur, in every space group.
- **Image ranking transfers to Wei:** failed images (F1 < 0.8) are 29 % of all, but only 4 % of the quarter AtomDuo trusts most (Gaussian with the official confidence: 56 % and 50 %). The ten experimental images contain no failure, so there the ranking cannot be tested.
- **Atom flags:** on Wei, red atoms are wrong 67 % of the time against 11 % for green ones. On the experimental images only 1 atom is red, and the invented border columns stay green: the flags do not catch them.

### Reliability against coverage
| Images kept | Synthetic test: failures / yield | Experimental: failures / yield | Wei: failures / yield |
|---:|---:|---:|---:|
| 25 % | 0.0% / 25.0% | 0.0% / 30.0% | 4.2% / 24.5% |
| 50 % | 0.0% / 50.0% | 0.0% / 50.0% | 4.3% / 47.9% |
| 75 % | 0.0% / 75.0% | 0.0% / 80.0% | 12.7% / 66.0% |
| 100 % | 0.4% / 99.6% | 0.0% / 100.0% | 28.7% / 71.3% |

### Flags
| Correct atoms | Synthetic test | Experimental | Wei |
|---|---:|---:|---:|
| Green | 99.92% of 291094 | 93.93% of 741 | 88.65% of 41601 |
| Red | 84.89% of 3395 | 0.00% of 1 | 33.28% of 4108 |

- Intervals by scene, and by group of repeated labels in Wei: synthetic test: F1 0.992 (0.989 to 0.994), gain over Gaussian +0.036 (0.033 to 0.039), 404 groups; experimental: F1 0.964 (0.951 to 0.975), gain over Gaussian +0.037 (0.029 to 0.044), 10 groups; Wei: F1 0.858 (0.816 to 0.896), gain over Gaussian +0.276 (0.187 to 0.368), 64 groups.
- Wei error in nm, one value per image (pixel sizes differ, so it is never pooled): raw: median 0.0150 nm (quartiles 0.0107 to 0.0183, 94 images); gaussian: median 0.0102 nm (quartiles 0.0076 to 0.0138, 94 images); ours: median 0.0064 nm (quartiles 0.0044 to 0.0095, 94 images). Wei by space group: AtomDuo beats the Gaussian blur in all 10 groups, for example Pm-3m (37 images) 0.721 → 0.880, P63/mmc (14) 0.534 → 0.767, R-3c (6) 0.339 → 0.820; full table in `final_results/wei_test/table_strata.csv`.

## 7. Figure: one success and one failure
![Validation figure](figures/validation_figure.png)

*Validation images.* Left to right: original, cleaned, reference against prediction, and what we would trust.

**Top, a noisy image (noise level 10).** All 26 columns are found, none invented, all green.

**Bottom, our worst image (noise level 11).** F1 is 0.25: 16 correct, 41 invented, 54 missed. Only a few pixels in the whole image received any signal, about two per column. The networks turn isolated pixels into small spots and the finder accepts them. The information is simply not there.

The warning is right, but **for a modest reason**: the background has no signal at all, so its noise cannot be measured and every atom is red by default. It means "this cannot be checked", not "we detected the false ones".

![Experimental figure](figures/experimental_figure.png)

**Two of the ten experimental images** (all ten: `figures/experimental_figure_all.png`). Every reference column is found (0 missed in both). The "invented" columns (red crosses, third column) sit on the image border, mostly along the bottom edge: columns cut by the frame that the reference leaves out. They are supported by the raw image, so they stay green. Note also the support below the particle: its columns look brighter than the platinum ones, although platinum is heavier, because HAADF intensity depends on column thickness as well as atomic number.

## 8. What it means physically
- **Electrons set a limit.** Following De Backer et al. (2016), we estimated the smallest position error an unbiased fit could reach (Cramér–Rao bound, with Poisson counting and our scan trace), for the cleaning network alone. With moderate noise we are close to it (0.29 px against 0.27 px). With strong noise the network falls **below** it (0.56 px against 0.84 px). That does not break physics: the network adds what it learned about how crystals are arranged, so **part of the position comes from habit, not from electrons**. That is exactly where a defect deserves the most doubt. *The bound is approximate, and the error counts only columns found within 2 px, which favours every method.*
- **A missing detection is not a vacancy**, and a spot is a projected column, not one atom.
- **Brightness is not composition.** In HAADF the intensity grows roughly with *n*·Z^1.7, so a thick column of lighter atoms can outshine a thin column of heavier ones.
- **Very faint columns are our weak point.** In BiFeO3 with added noise, AtomDuo finds only 40 % (medium noise) and 7 % (strong noise) of the faint iron columns.

## 9. Pretty is not true
We asked a general image generator (Nano Banana, by Google) to clean three noisy synthetic images. All three results look flawless.

| Image | Nano Banana | Restormer alone |
|---|---|---|
| Moderate noise, one column erased | F1 1.00, hole respected | 0.99 |
| Strong noise | 0.85 | 0.97 |
| Strong noise, one column erased | **0.69: 36 invented columns**, and the particle is gone | 0.97 |

![Nano Banana](figures/nano_banana_en.png)

It also changed the framing. We aligned its output to the correct answer, which favours it. Three images are an example, not a benchmark.

## 10. Explored and left out
- **Edit map.** A third network that sees the raw and cleaned images (and, in a later version, compares them with cross-attention) and points at invented and lost columns. Trained only on synthetic images, it never saw BiFeO3, yet on BiFeO3 it flags AtomDuo's invented columns with AUC 0.98–1.00 (our confidence: 0.68–0.81). On the platinum series it does not help (`particle_1`: 0.69–0.72 against 0.72). The rule fixed beforehand required a gain on `particle_1`, so it is not part of the method.
- **3D training scenes** (relaxed 3D nanoparticles projected to 2D). No change on platinum; on BiFeO3 with noise more faint columns are found, but up to 23 % of erased faint columns are drawn back. Used only for visualisation.
- **A grid search for faint columns** and a **lattice-regularity check**: small or no gains on the challenge data.
- **A warning for missed columns** (Oscar Contreras Carrasco): Delaunay triangles over the detected columns point at lattice holes where the raw image still has signal. On AtomDuo's `ladder` validation output it raised 12 877 warnings for 721 missed columns; only 91 were real missed columns (precision 0.7 %, recall 13 %), and the raw-signal score ranks them only moderately (AUC 0.80). On these nanoparticles many large triangles are not vacant lattice sites. Not used.
- **Conformal risk control for the image confidence** (Oscar Contreras Carrasco, `annex/conformal_confidence/`). Built on the official Gaussian baseline: it turns an image ranking into a failure rate with a statistical guarantee on synthetic data (AUROC 0.984 against 0.611 for the official confidence on the synthetic test). Applying it to AtomDuo is future work.
- **Denoising and per-image audit** (Diego Hernan Loza Fernandez, `annex/denoising_audit/`): NAFNet and ResUNet denoisers and an audit with Patterson descriptors, a one-class SVM and lattice-hole checks. An earlier exploration, evaluated on part of the synthetic test before freezing (see section 12).

## 11. What the data show, and what they do not
**They show**
- With noise, cleaning improves both detection and position, with the same finder.
- The kind of noise used in training matters more than the network.
- Training against repainting reduces invented columns on real images.

**They do not show**
- **True atomic positions.** Scores measure agreement with a reference, and in real images that reference is approximate.
- **Performance on any microscope or material.** The synthetic images are drawn, not physically simulated. Ten experimental images are a small sample.
- **That a missing detection is a missing atom**, or that a red atom is false.
- **A probability valid on real images.** Our confidence is too optimistic there, and on real data it is not clearly better than the official one.
- **Stability across trainings.** AtomDuo was trained once. In the same-recipe comparison, changing the seed moved F1 by up to 0.004.

## 12. How we kept the test honest
- Everything was chosen with `ladder` validation, our realistic noise, the unlabelled real series and BiFeO3. These are therefore **not independent tests**.
- AtomDuo had not seen the synthetic test, the ten experimental images or Wei before the final evaluation. `run_final.py` refuses to run twice.
- **What we did see before.** On 15 December we ran the official baselines on the three sets, and published networks on the synthetic test and the experimental images. Before the method was frozen, team members also ran exploratory models (an earlier single-network version and a NAFNet) on the ten experimental images and on part of the synthetic test. The choice of AtomDuo was made on validation and on the unlabelled real series only.
- The confidence was trained on validation scenes. We report it on scenes left out of that training. The final version uses all of them, so the rehearsal flags and coverage are optimistic.
- `particle_1` closely resembles the ten experimental images. We never trained with it; we used it only as a control.
- Different noise levels of one scene are not independent: intervals resample scenes.

## Licenses
Our code and trained weights: MIT. ParticleLocSeg and Wei: CC BY 4.0. BiFeO3: CC BY 4.0. Restormer: MIT. Challenge starter: MIT. BM3D: non-commercial use, only for comparisons during development.

## References
1. Eliasson, H. and Erni, R. Localization and segmentation of atomic columns in supported nanoparticles for fast scanning transmission electron microscopy. *npj Computational Materials* 10, 168 (2024). [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0). Data: [doi:10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716)
2. Wei, J., Blaiszik, B., Morgan, D. and Voyles, P. Benchmark Dataset for Locating Atoms in STEM images. [doi:10.18126/E73H-3W6N](https://doi.org/10.18126/E73H-3W6N)
3. Wei et al. Benchmark tests of atom segmentation deep learning models with a consistent dataset. *Microscopy and Microanalysis* 29(2), 552–562 (2023). [doi:10.1093/micmic/ozac043](https://doi.org/10.1093/micmic/ozac043)
4. Zamir, S. W. et al. Restormer: Efficient Transformer for High-Resolution Image Restoration. [arXiv:2111.09881](https://arxiv.org/abs/2111.09881)
5. Chen, L. et al. Simple Baselines for Image Restoration (NAFNet). [arXiv:2204.04676](https://arxiv.org/abs/2204.04676)
6. Lin, R. et al. TEMImageNet training library and AtomSegNet deep-learning models. *Scientific Reports* 11, 5386 (2021). [doi:10.1038/s41598-021-84499-w](https://doi.org/10.1038/s41598-021-84499-w)
7. De Backer, A. et al. StatSTEM: an efficient approach for accurate and precise model-based quantification of atomic resolution electron microscopy images. *Ultramicroscopy* 171, 104–116 (2016). [doi:10.1016/j.ultramic.2016.08.018](https://doi.org/10.1016/j.ultramic.2016.08.018)
8. Plotnick, R. E. et al. Lacunarity analysis: a general technique for the analysis of spatial patterns. *Physical Review E* 53(5), 5461–5468 (1996).
9. BiFeO3 STEM data. [zenodo.org/records/4555979](https://zenodo.org/records/4555979)

## Team
Diego Hernan Loza Fernandez, Félix Ugarte Cejas, José Omar Arzabe Maure, José Luis Fernández Miranda, Laura Andrea Nina Peñaloza, Nancy Ninoska Tapias Pozo, Oscar Contreras Carrasco, Sergio Cespedes Montaño. Affiliations: TBD.
