# Results

All numbers below come from `results/*.json`, produced by
`python scripts/run_experiments.py`. A fixed set of seeds makes them bit-for-bit
reproducible on the same software stack. Figures are in `figures/`.

**Setting.** The setting is the challenge notebook's: a 48×48 lattice, $x_{Se}=0.45$, the Kawasaki protocol
(450 sweeps, 150 burn-in, a sample every 30), 8 px per site and image noise σ = 0.12 unless
stated otherwise.

**Targets.** Each target is the final state of an independent MC run, with seeds that the library never uses.

**Library.** The library has 2 MC runs × 10 samples at each grid point. Each sample is rendered and passed
through the same unsupervised detection as the target. The k-means baseline re-assigns
library images for every target, so it uses 6 samples per grid point to keep the cost down.

### Methods compared

| key | descriptor | input |
|---|---|---|
| physics-12 (true lattice) | notebook's 12 NN configurations | **true** simulated lattice (not image-based; an upper bound) |
| physics-12 (image) | same | lattice detected from the image |
| expert NN+NNN | 102 D4 orbits of centre + 8 neighbours, designed by hand | detected lattice |
| k-means-12 | notebook baseline: k-means on 3×3-site windows | image |
| **auto (ours)** | Markov-blanket + discovered-symmetry orbit codebook | image → detected lattice |
| **auto + model selection (ours)** | as auto; parameters whose interaction was *not* discovered are fixed at 0 | image → detected lattice |
| neural, direct | small CNN (24.6k weights) trained on simulations; parameters read from its head | image |
| neural soft codebook + fit | the same CNN's 12-type soft histogram, fitted like every other codebook | image |
| **auto + pooled shells (ours)** | as auto, plus a joint test of each symmetry orbit (finds weaker couplings) | image → detected lattice |
| **auto + sufficient stats (ours)** | unlike-pair fraction per discovered shell (2–3 numbers), Gaussian-likelihood fit; undiscovered interactions fixed at 0 | image → detected lattice |
| cluster expansion + CV | pair + triplet correlations, clusters chosen by cross-validation on the library | image → detected lattice |
| pseudo-likelihood ℓ1 | "inverse Ising": logistic regression of each site on its 12 candidate neighbours, ℓ1-selected; **no simulation library** | image → detected lattice |

---

## 1. Headline numbers

All values are RMSE in units of $k_BT$; lower is better.

**Two species, nearest-neighbour model and noise:**

| method | NN model, $w_0$ (28 images) | noise σ = 0.3, $w_0$ (9) | noise σ = 0.5, $w_0$ (9) | distinguishability d′ |
|---|---|---|---|---|
| physics-12 (true lattice) | 0.027 | 0.022 | 0.022 | 2.19 |
| physics-12 (image) | 0.027 | 0.026 | 0.054 | 2.17 |
| k-means-12 | 0.083 | 0.297 | 0.519 | 0.90 |
| **auto** | 0.027 | 0.027 | 0.061 | 2.17 |
| **auto + pooled shells** | 0.027 | 0.027 | 0.072 | – |
| **auto + sufficient stats** | **0.025** | 0.036 | 0.061 | – |
| cluster expansion + CV | 0.027 | 0.033 | 0.047 | – |
| pseudo-likelihood ℓ1 | 0.077 | 0.215 | 0.382 | – |
| neural, direct | 0.039 | 0.054 | 0.052 | – |
| neural codebook | 0.029 | 0.028 | **0.038** | **2.24** |

**Two species, extended models** (written as first parameter / second parameter):

| method | NN+NNN, $w_0$ / $w_1$ (24 images) | anisotropic, $w_0$ / $\delta w_x$ (18 images) |
|---|---|---|
| physics-12 (image) | 0.075 / 0.057 | 0.090 / 0.206 |
| expert NN+NNN (told the answer) | 0.043 / **0.043** | – |
| k-means-12 | 0.129 / 0.107 | – |
| **auto** | 0.053 / 0.055 | 0.069 / 0.162 |
| **auto + model selection** | 0.062 / 0.067 | 0.057 / 0.108 |
| **auto + pooled shells** | 0.056 / 0.056 | 0.069 / 0.162 |
| **auto + sufficient stats** | 0.073 / 0.062 | 0.068 / 0.114 |
| cluster expansion + CV | 0.060 / 0.051 | 0.060 / 0.118 |
| pseudo-likelihood ℓ1 | **0.036** / 0.045 | 0.062 / 0.078 |
| neural, direct | 0.055 / 0.047 | 0.041 / 0.073 |
| neural codebook | 0.048 / 0.044 | **0.039 / 0.061** |

**Three species** (site accuracy 95.9 % at σ = 0.12):

| method | NN, $w_0$ (28 images) | NN+NNN, $w_0$ / $w_1$ (24 images) |
|---|---|---|
| physics codebook, true lattice (63 bins) | 0.029 | – |
| physics codebook, image (63 bins) | 0.030 | **0.048** / 0.049 |
| expert NN+NNN (2862 bins) | – | 0.172 / 0.091 |
| **auto** | 0.030 | 0.056 / 0.048 |
| **auto + pooled shells** | 0.043 | 0.108 / 0.061 |
| **auto + sufficient stats** | 0.034 | 0.068 / 0.088 |
| cluster expansion + CV | 0.035 | 0.070 / 0.062 |
| pseudo-likelihood ℓ1 | 0.178 | 0.075 / **0.039** |
| neural, direct | 0.042 | 0.055 / 0.054 |
| neural codebook | **0.030** | 0.049 / 0.051 |

The same numbers are drawn in `figures/summary_rmse.png`.

**Error bars (9-block method).** For the NN model, the full-image standard error is
sd(9 block estimates)/3 ≈ 0.030. The ±2σ interval contains the true $w_0$ in **96 %** of the 28 test images for
physics-12 and for auto, which is well calibrated (95 % expected).

Cost per 48×48 image (`results/timing.json`):

| step | time |
|---|---|
| lattice + species detection | 0.51 s |
| learning the auto codebook | 0.06 s |
| one histogram | 0.07 ms |
| one MC run (numba; the notebook's pure-Python loop takes tens of seconds) | 0.22 s |
| learning the k-means codebook | 2.6 s |
| one k-means histogram | 60 ms |
| training one neural model (480 simulated images, 15 epochs, CPU) | ~14 min |
| pseudo-likelihood ℓ1, one image (5-fold CV over 12 penalties) | ~1.3 s |
| one neural histogram | ~50 ms |

---

## 2. NN model (the notebook's model): competitive with the textbook descriptor
`figures/nn_recovery.png`, `results/nn.json`

* **Codebook recovered.** Discovery found the **4 nearest neighbours and the full D4 group, which is exactly the 12-bin
  physics codebook, in 28/28 images.** It was not told the neighbourhood, the symmetry
  or the interaction range.
* **Same accuracy.** As a result, auto matches physics-12 to three decimals (RMSE 0.027). It even matches
  physics-12 applied to the **true** lattice, because species detection is essentially perfect at
  σ = 0.12 (0.02 % of sites wrong).
* **k-means is worse and biased.** k-means-12 is three times worse (RMSE 0.083) and biased at weak segregation: true
  0.25 is estimated as 0.33, and true 0.40 as 0.55. Its clusters encode window position,
  background and noise, not chemistry.

## 3. Distinguishability (the challenge's metric)
`figures/distinguishability.png`, `results/distinguish.json`

d′ measures how far the descriptor distance between images at $w_0$ and at $w_0+0.1$ exceeds the spread between
replicate images (8 replicates per value).
* **Auto vs baselines.** Auto and physics-12 reach mean d′ = 2.17 (true lattice: 2.19). k-means reaches 0.90 and is
  negative (indistinguishable) for $w_0<0.6$.
* **Limit of one image.** Below $w_0\approx0.6$ even the best descriptor gives d′ ≈ 0.4–1.5. A single 48×48 image cannot
  reliably separate Δw₀ = 0.1 in the weak-segregation regime; this is a limit of the data, not
  of the descriptor. Near the transition ($w_0\approx0.85$) d′ peaks at 5.4.

## 4. Noise
`figures/noise.png`, `results/noise.json`

| σ | sites mis-classified | physics-12 (img) | auto | k-means |
|---|---|---|---|---|
| 0.05 | 0.00 % | 0.022 | 0.022 | 0.042 |
| 0.12 | 0.02 % | 0.022 | 0.022 | 0.057 |
| 0.20 | 0.52 % | 0.025 | 0.025 | 0.074 |
| 0.30 | 3.4 % | 0.026 | 0.027 | 0.297 |
| 0.40 | 7.9 % | 0.044 | 0.047 | 0.406 |
| 0.50 | 12.9 % | 0.054 | 0.061 | 0.519 |

* **Robust up to σ = 0.3.** The detect-then-count pipeline stays at the noise-free level up to σ = 0.3.
* **k-means collapses.** k-means falls apart above σ = 0.2. This answers notebook exercise 1: it is biased, not just
  uncertain.
* **Why auto lags slightly at high noise.** At σ ≥ 0.3, auto occasionally admits extra offsets (2–3 of 9 images), as predicted in
  `THEORY.md` §4.4: label noise breaks the screening property. This costs a little
  (0.061 vs 0.054 at σ = 0.5). The fit stays nearly unbiased because library images are rendered at
  the same noise level and pass through the same detector, so they carry the same mis-classification
  statistics as the target.

## 5. Beyond NN: next-nearest neighbours
`figures/nnn_recovery.png`, `results/nnn.json`

Library: $w_0\in[0,1]$ × $w_1\in[-0.3,0.3]$ (77 points). There are 8 truths × 3 seeds.
* **Expert baseline.** The hand-designed expert NN+NNN codebook is the best (0.043 / 0.043). This is what a physicist
  would build after being *told* that NNN matters.
* **Auto.** Auto (0.053 / 0.055) beats physics-12 on $w_0$ (0.075) and matches it on $w_1$. It
  discovered the diagonals in 14/24 images; in all of them the result is exactly the expert's 102-bin
  codebook (13 cases; one image also kept a D2 group, giving 168 bins). It missed them in 10/24, mostly the
  weak $|w_1|=0.1$ truths and the $w_1=0$ truth, where it correctly finds nothing.
* **Model selection.** Auto + MS is *worse* here (0.062 / 0.067). When a weak $w_1=\pm0.1$ is missed, forcing
  $w_1=0$ costs 0.1. When it is found, MS changes nothing.
* **Why physics-12 still estimates w1.** Physics-12 can still estimate $w_1$ reasonably, because NN statistics are *correlated*
  with $w_1$. They are not sufficient, though: the $w_0$–$w_1$ degeneracy shows up as biases, for example truth
  (0.7, −0.1) → (0.60, −0.02) and (0.35, −0.25) → (0.43, −0.30).

## 6. Beyond NN: anisotropy (symmetry must not be imposed)
`figures/aniso_recovery.png`, `results/aniso.json`

Library: $w_0\in[0.1,0.8]$ × $\delta w_x\in[0,0.6]$ (56 points). There are 6 truths × 3 seeds.
* **Physics-12 cannot see it.** Physics-12 imposes D4, which merges x-bonds with y-bonds, so it cannot measure
  $\delta w_x$ directly (RMSE 0.206).
* **Auto keeps the x/y distinction.** Auto rejected the four x↔y-swapping symmetries in 13 of the 15 anisotropic images,
  usually keeping the D2 group (18 bins), so horizontal and vertical pairs stay distinguishable
  (`figures/demo_aniso.png`). It correctly kept the full D4 for all 3 isotropic ($\delta w_x=0$) images.
* **Model selection helps here.** Auto + MS is best (0.057 / 0.108, half the physics-12 error on $\delta w_x$). When D4 is
  accepted, the image shows no detectable anisotropy, and fixing $\delta w_x=0$ is the
  right call.

## 6b. Neural-network baseline
`isingdesc/neural.py`, models in `results/models/`

**Design.** A fully convolutional network (24.6k weights) maps the image to a soft assignment of every atom site to
12 learned types (output stride 8 = one cell per atom; receptive field 40 px = 5 atoms). The mean over
sites is a 12-number histogram, and a small head regresses the parameters from it.
* **What is built in.** No symmetry and no neighbourhood are built in. The only augmentation is translation by whole sites.
* **Training data.** Training uses 480 simulated images per model family, at parameters drawn uniformly from the
  library box, with seeds disjoint from every test image.
* **Loss.** MSE + 0.05 × per-site entropy (to sharpen the assignments).
* **Noise.** The NN-family model is trained with noise drawn from [0.05, 0.5], so one model serves every noise level.

**Training.** Without batch normalisation the softmax started uniform (entropy = ln 12) and never learned; BN on the
logits fixed this. Final validation RMSE: NN family 0.059; NNN family 0.088 / 0.070; anisotropic family
0.052 / 0.091.

**Results.**
* **Where it wins and where it ties.** The soft-codebook histogram, fitted like any other codebook, is the most accurate
  method in the hard tests: noise σ ≥ 0.4, diagonals, anisotropy, and distinguishability. On the plain NN
  model and at noise ≤ 0.3 it ties or is marginally behind (0.029 vs 0.027; 0.028 vs 0.027 at σ = 0.3). Nothing can
  beat a sufficient statistic there (THEORY §3).
* **Noise.** It is clearly better at high noise (0.038 vs 0.061 at σ = 0.5), because it never makes hard Se/Te decisions.
* **Diagonals.** It approaches the told-the-answer expert codebook (0.048 / 0.044 vs 0.043 / 0.043).
* **Anisotropy.** It is the best by a wide margin (0.039 / 0.061).
* **Direct regression.** Reading the parameters straight from the head is worse than using the histogram with the library fit
  (e.g. 0.039 vs 0.029 on the NN model).

**What it costs.**
1. It must be trained on simulations of the right model family, so it has to be *told* which parameters vary.
2. Its 12 types cannot be named. It also invented a special type for the image border (an edge effect).
3. It does not say *what* changed in the physics.

The statistical method needs no training, uses one image, and reports explicitly which neighbours
and symmetries the data supports. **The two are complementary:** discover the structure with the statistical
method, then use a network trained on that model family for the most precise numbers.

## 6c. Methods from the literature, and our improvements
`isingdesc/estimators.py`, derivations in THEORY §8

**Pseudo-likelihood ℓ1 ("inverse Ising").** This method needs no simulation library at all.
* **Best on diagonal couplings.** It is the best method on the NN+NNN $w_0$ (0.036, better than the expert codebook).
* **Weak on the plain NN model** (0.077). The error comes from the strongly ordered images: per-$w_0$ RMSE is 0.02–0.04
  for $w_0\le0.7$ but 0.13–0.14 at 0.85 and 1.0. There, 450 sweeps do not reach equilibrium, so the
  conditional probabilities it fits are not those of the Gibbs distribution. Library methods are immune,
  because the library is simulated with the same protocol.
* **Fragile to label noise.** It treats every detected Se/Te label as exact, and mistakes attenuate the couplings
  towards zero (errors-in-variables). With 3 species (4 % of sites wrong) it is biased by −0.13. At σ = 0.5
  its error is 0.38. Library methods see the same mistakes in the library images, so their errors cancel.

**Cluster expansion + CV.** This is the alloy-theory approach: pair and triplet correlations, with clusters chosen by
cross-validation on the library. It is solid everywhere and never the worst. It is the best "classical" method at
σ = 0.5 (0.047), because averaged pair correlations are less sensitive to isolated mistakes than full patterns.

**Our improvements.**
* **Pooled shells.** Testing all 4 symmetry-equivalent positions together raises the detection rate of weak diagonals,
  $|w_1|=0.15$, from 4–5/10 to 7–8/10, and of 3-species diagonals from 3/24 to 11/24 images. It does not improve
  the accuracy, though. Weak couplings found this way add many bins (102, and 2862 for 3 species), and the
  extra variance cancels the gain. It also admits more false offsets at high noise (0.072 vs 0.061 at σ = 0.5).
* **Sufficient statistics.** Counting only the unlike pairs per discovered shell is the smallest possible descriptor
  (THEORY §8.3). It gives the best result on the NN model (0.025). But it is *all-or-nothing*: if a shell is
  missed, nothing else in the descriptor carries information about that interaction.
  * Leaving a missed $w_1$ free gives errors of ±0.3 along the $w_0+w_1$ ridge (NN+NNN RMSE 0.12).
  * Fixing undiscovered interactions to 0 (as in auto + MS) brings it to 0.073 / 0.062.
  * The full histogram (auto) is more forgiving, because its 12 NN bins still carry *indirect* information on $w_1$.

**Did we beat the expert codebook?** On the NN+NNN test, yes: pseudo-likelihood beats it on $w_0$ (0.036 vs 0.043)
and ties it on $w_1$ (0.045 vs 0.043), without being told about diagonals and without simulations. With
3 species, every automatic method beats the 2862-bin expert codebook by a factor 2–3. The lesson is that **a codebook
that is too large is worse than a slightly incomplete one** (THEORY §6.2).

## 6d. Three species
`results/k3.json`, `results/k3nnn.json`, `figures/k3_recovery.png`, `figures/k3nnn_recovery.png`

**Setting.** Composition (0.40, 0.30, 0.30). The STM peak heights are 0.70 / 0.975 / 1.25. Every unlike pair costs $w_0$
(and $w_1$ for diagonals).
* **Species detection.** A 3-component Gaussian mixture on the site intensities (the number of species is given in this benchmark; BIC selection is available). 95.9 % of sites are correct at σ = 0.12.
* **NN model.** The generalised CMH test finds the 4 nearest neighbours and D4, i.e. the 63-bin codebook, in **27/28** images.
  Auto then equals the physics codebook (0.030). The neural codebook ties.
* **NN+NNN model.** The diagonals are much harder to detect with 3 species: (K−1)² = 4 degrees of freedom spread the
  signal, and 4 % label errors blur it. Auto finds them in 3/24 images, pooled shells in 11/24. Yet the 63-bin
  NN codebook (0.048 / 0.049) is the best on $w_0$, because it has few bins.

## 7. Calibration of the discovery steps
`results/discover.json`, 20 independent images per row

| truth | most frequent outcome | rate |
|---|---|---|
| NN, $w_0$ = 0.2 / 0.4 / 0.55 / 0.8 / 1.0 | 4 NN, D4, 12 bins (correct) | 20, 20, 19, 20, 17 of 20 |
| NNN $w_0$=0.4, $w_1$=+0.3 | 8 nbrs, D4, 102 bins (correct) | 20/20 |
| NNN $w_0$=0.5, $w_1$=−0.3 | 8 nbrs, D4, 102 bins (correct) | 19/20 |
| NNN $w_0$=0.4, $w_1$=+0.15 | NNN found | 5/20 (power limit) |
| NNN $w_0$=0.5, $w_1$=−0.15 | NNN found | 4/20 (power limit) |
| aniso $\delta w_x$ = 0.6 / 0.4 / 0.2 | D2 found | 20, 19, 3 of 20 |

* **False positives.** In 100 NN-only images: 3 false blanket additions (all at $w_0=1.0$, deep in the
  phase-separated regime where 450 sweeps are not in equilibrium) and 1 false symmetry
  rejection.
* **Detection threshold.** On one 48×48 image the method detects $|w_1|\gtrsim0.3$ and $\delta w_x\gtrsim0.4$
  reliably. Weaker couplings need larger images, because the CMH statistic grows linearly with the number of sites.

## 8. Limitations
* **Species step.** The image → lattice step assumes a crystalline image with point-like atoms, and it uses
  BIC to choose the number of species. Any number of species is supported. With 3 species the site error (4 %)
  limits every method that relies on hard labels, and pseudo-likelihood the most.
* **What the pipeline learns.** The codebook is *learned* (its neighbourhood, symmetry and bins come from data), but its
  form, a histogram of local patterns, is chosen by design. It is justified by the
  sufficiency argument (THEORY §3), not learned end-to-end.
* **High-w0 targets.** Above $w_{0,c}\approx0.88$ the MC protocol is out of equilibrium, so estimates there are
  protocol-relative (the target and the library share the protocol).
* **Uncertainty.** The 9-block error bars are computed for the codebook methods on the NN model (96 % coverage). They are not
  yet computed for the 2-parameter fits or for the neural methods.
* **Single image size.** Everything here uses a 48×48 field of view, which sets the power limits above.
