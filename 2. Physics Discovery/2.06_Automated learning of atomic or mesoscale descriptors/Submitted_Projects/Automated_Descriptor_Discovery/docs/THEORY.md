# Theory and derivations

This document derives every ingredient of the method and states the assumptions each
one needs. Notation: $s_i\in\{0,1\}$ is the species on site $i$ (1 = Se, bright;
0 = Te, dark), $\sigma_i = 2s_i-1 \in\{-1,+1\}$ is the Ising spin, $N$ is the number of sites, and
energies are in units of $k_BT$.

---

## 1. The model and its Ising form

### 1.1 Hamiltonian
The challenge notebook penalises unlike nearest-neighbour (NN) pairs. We add two
extensions that the challenge itself mentions (*"adding next-nearest-neighbor interactions"*)
plus a symmetry-breaking one:

$$
E(s) = w_0\!\!\sum_{\langle ij\rangle_{NN}}\![s_i\ne s_j]
     \;+\; w_1\!\!\sum_{\langle ij\rangle_{NNN}}\![s_i\ne s_j]
     \;+\; \delta w_x\!\!\sum_{\langle ij\rangle_{x}}\![s_i\ne s_j].
$$

The last sum runs over NN bonds along $x$ only, so $w_x = w_0+\delta w_x$ and $w_y = w_0$.

### 1.2 Mapping to the Ising model
Because $[s_i\ne s_j] = (1-\sigma_i\sigma_j)/2$,

$$
E = \text{const} - \sum_{\langle ij\rangle} J_{ij}\,\sigma_i\sigma_j,\qquad
J_{NN} = \tfrac{w_0}{2},\quad J_{NNN} = \tfrac{w_1}{2},\quad J_x = \tfrac{w_0+\delta w_x}{2},\ J_y=\tfrac{w_0}{2}.
$$

The composition is fixed (the Monte Carlo only swaps atoms), so this is the Ising model
at fixed magnetisation $m = 2x_{Se}-1 = -0.1$.

### 1.3 Where the phase transition sits
Onsager's critical coupling for the isotropic square lattice is $J_c=\tfrac12\ln(1+\sqrt2)\approx0.4407$,
so phase separation starts at

$$
w_{0,c} = \ln(1+\sqrt 2) \approx 0.881 .
$$

At fixed $m=-0.1$ the coexistence curve is reached where the spontaneous magnetisation
$m^*(J) = [1-\sinh^{-4}(2J)]^{1/8}$ equals $0.1$. Solving gives $\sinh(2J) = 1 + O(10^{-9})$,
which is indistinguishable from $J_c$. For the anisotropic model the critical line is
$\sinh(2J_x)\sinh(2J_y)=1$.

Two consequences for the benchmark:
* the parameter range $w_0\in[0,1.2]$ crosses the transition;
* above $w_{0,c}$ the 450-sweep protocol does not reach equilibrium (coarsening).

Target and library use the *same* protocol, so the comparison stays consistent, but large
$w_0$ estimates are protocol-dependent.

---

## 2. Kawasaki Monte Carlo is correct
A move picks two sites uniformly at random. If they hold different species, it proposes
swapping them, which keeps the composition fixed.

* **Symmetric proposal.** The proposal probability is symmetric, $T(s\to s') = T(s'\to s) = 2/N^2$.
* **Detailed balance.** The Metropolis acceptance $A=\min(1,e^{-\Delta E})$ then satisfies
  $\pi(s)T(s\to s')A(s\to s') = \pi(s')T(s'\to s)A(s'\to s)$ with $\pi\propto e^{-E}$, restricted to
  the fixed-composition subspace.
* **Ergodicity.** Any configuration can reach any other one by swaps, so the chain is ergodic there.
* **Local energy difference.** $\Delta E$ is computed from the bonds touching the two sites. If the two sites are
  neighbours, their shared bond is counted in both "before" and "after". It is unlike in
  both states (the two atoms differ before the swap and after it), so its contributions cancel
  and $\Delta E$ is exact. This argument holds for NN, NNN and anisotropic bonds alike.

---

## 3. Why configuration histograms work: sufficiency

### 3.1 The pattern histogram is a sufficient statistic
Let $\partial i$ be the set of sites that interact with $i$ (its Markov blanket). For any
Gibbs field, the Hammersley–Clifford theorem writes

$$E(s)=\sum_{C}V_C(s_C),$$

where every clique $C$ that contains $i$ satisfies $C\subseteq\{i\}\cup\partial i$.
Distributing each clique's energy equally over its members gives

$$
E(s) = \sum_i \phi\big(\pi_i(s)\big),\qquad \phi(\pi_i) = \sum_{C\ni i}\frac{V_C(s_C)}{|C|},
$$

where $\pi_i(s)=(s_i,s_{\partial i})$ is the *local pattern* at site $i$. Hence

$$
P(s\mid\theta) = \frac{1}{Z(\theta)}\exp\Big(-\sum_{p} n_p(s)\,\phi_\theta(p)\Big),
$$

where $n_p(s)$ counts how often pattern $p$ occurs. By Fisher–Neyman factorisation,
**the pattern histogram $\{n_p\}$ over a neighbourhood that contains the Markov blanket is a
sufficient statistic for every parameter of the model.** Nothing is lost by
summarising the image with it.

### 3.2 Symmetry
If every $V_C$ is invariant under a group $G$ of lattice symmetries, then $\phi(p)=\phi(gp)$.
In that case only the **orbit counts** $n_{[p]}=\sum_{p'\in Gp}n_{p'}$ enter the likelihood, so they are
sufficient too. Merging patterns into orbits removes redundant bins and lowers the variance
of each bin, and it costs no information. If the true symmetry is *smaller* than the
group used for merging, the orbit counts are **not** sufficient. That is why the symmetry must
be discovered rather than imposed.

### 3.3 Consequences for the codebooks compared here

| model | NN codebook (12 bins) | NN+NNN codebook (102 bins) |
|---|---|---|
| NN only | sufficient: $U_1 = \tfrac12\sum_i u_i$ is a function of the bin | sufficient but redundant |
| NN + NNN ($w_1\ne0$) | **not sufficient**: the number of unlike diagonal pairs is not a function of the 12 bins | sufficient |
| anisotropic ($\delta w_x\ne0$) | **not sufficient**: D4 merges x-bonds with y-bonds | not sufficient (D4); sufficient with D2 |

Here $u_i$ is the number of unlike NN of site $i$.

The goal of the method is therefore precise: **find the smallest neighbourhood that
contains the Markov blanket, and the largest group under which the statistics are invariant,
using only the image.** The orbit histogram is then sufficient and as compact as possible.

### 3.4 Counting bins (Burnside's lemma)
The number of orbits of the $2^{1+K}$ binary patterns under a group $G$ is
$|G|^{-1}\sum_{g\in G}2^{c(g)}$, where $c(g)$ is the number of cycles of $g$ on the $1+K$ sites
(the centre is always a fixed point).

**NN under D4** (1 + 4 sites):

| element | $2^{c(g)}$ |
|---|---|
| identity | $2^5 = 32$ |
| two 90° rotations | $2^2 = 4$ each |
| 180° rotation | $2^3 = 8$ |
| two axis mirrors | $2^4 = 16$ each |
| two diagonal mirrors | $2^3 = 8$ each |

Total $96$, and $96/8 = \mathbf{12}$. This is the notebook's physics codebook.

**NN+NNN under D4** (1 + 8 sites): $512+2\cdot8+32+2\cdot64+2\cdot64=816$, and $816/8=\mathbf{102}$.

**NN under D2** $=\{1,m_x,m_y,C_2\}$: $(32+16+16+8)/4=\mathbf{18}$.

These counts match what the pipeline produces (`results/discover.json`).

---

## 4. Step A: discovering the Markov blanket from one image

### 4.1 Screening property
For a Markov random field with blanket $\partial i$,

$$
s_i \;\perp\!\!\!\perp\; s_{i+\delta}\;\big|\; s_{B}\qquad \text{whenever } \partial i\subseteq B,\ \delta\notin B .
$$

Equivalently, the conditional mutual information $I(s_i;s_{i+\delta}\mid s_B)$ is zero. If
$\delta\in\partial i$ and $B$ does not yet contain it, the information is generically positive.
The canonical (fixed-composition) ensemble satisfies this only up to $O(1/N)$, by
equivalence of ensembles.

### 4.2 Why the Cochran–Mantel–Haenszel test is the right one
For a pairwise field in lattice-gas variables, the conditional log-odds of site $i$ are

$$
\log\frac{P(s_i=1\mid s_{\partial i})}{P(s_i=0\mid s_{\partial i})}
= -\sum_{\delta}w_\delta\big([1\ne s_{i+\delta}]-[0\ne s_{i+\delta}]\big)
= -\sum_\delta w_\delta + \sum_\delta 2w_\delta\, s_{i+\delta}.
$$

This is **additive** in the neighbours. Within every stratum (fixed pattern on the
other members of the blanket), the odds ratio between $s_i$ and $s_{i+\delta}$ is therefore
the same number, $e^{2w_\delta}$. Testing $H_0$: "common odds ratio = 1" is exactly what the
CMH test does. It has 1 degree of freedom, and it is locally most powerful against a common log-odds
shift.

The full-interaction G-test ($2N\hat I\sim\chi^2_{\text{df}}$, with df equal to the number of strata) spreads
its power over alternatives the physics cannot produce. On one 48×48 image it misses
NNN couplings of $w_1=0.3$ ($G=13.7$ against a threshold of about 14.5). The CMH statistic is

$$
\chi^2_{\rm CMH}=\frac{\big(\big|\sum_k (a_k-\mathbb E a_k)\big|-\tfrac12\big)^2}{\sum_k \operatorname{Var}a_k},
\qquad
\mathbb E a_k=\frac{r_kc_k}{n_k},\quad
\operatorname{Var}a_k=\frac{r_k(n_k-r_k)c_k(n_k-c_k)}{n_k^2(n_k-1)},
$$

where, in stratum $k$, $a_k$ counts sites with $s_i=s_{i+\delta}=1$, $r_k$ and $c_k$ are the margins, and
$n_k$ is the stratum size.

### 4.3 Algorithm
Start with $B=\varnothing$. Among the candidate offsets with $|\delta|\le 2$ lattice units
(12 offsets: NN, NNN and the third shell), add the one with the smallest CMH p-value if
$p<\alpha/|\text{remaining}|$ (Bonferroni, $\alpha=10^{-2}$). Stop otherwise. Then run the
shrink phase: repeatedly remove the member with the largest p-value given all other members, if
$p\ge\alpha/|B|$.

* **No interaction range is assumed.** Third-shell offsets are tested and correctly rejected (§6 of `RESULTS.md`).
* **Nothing detected.** If nothing passes (for example a random alloy, $w_0=0$), the first coordination shell of the
  *detected* lattice is used. This is a purely geometric fall-back.

### 4.4 Caveats
* **Overlapping patterns.** Neighbouring sites share neighbours, so the samples are not independent. The χ²
  calibration is therefore approximate. We handle this with a block-robust variance for the CMH numerator
  (tile sums of the per-site scores $u_i=(s_i-\bar s_k)(s_{i+\delta}-\bar x_k)$, whose total is
  $\sum_k(a_k-\mathbb E a_k)$) and with an IAMB shrink phase (Tsamardinos et al., 2003) that re-tests each
  member given all the others. Empirically, 3 false additions occurred in 100 NN-only images, all at
  $w_0=1.0$, deep in the non-equilibrated phase-separated regime (`results/discover.json`).
* **Mis-classification.** Independent label noise destroys exact screening: the noisy NN do not
  fully shield the centre. At high image noise, extra offsets can be admitted. This is
  correct behaviour for an information-seeking descriptor, but it means the blanket of the
  *observed* field is not the physical one.

---

## 5. Step B: discovering the symmetry

* **Candidate maps.** These are the integer matrices $M$ (entries in $\{-1,0,1\}$, $|\det M|=1$) that preserve the
  *detected* lattice metric $G = B^\top B$, where $B$ holds the measured basis vectors. That is,
  $M^\top G M = G$. For the square lattice found here this is the 8-element D4, but it is
  derived from the measured geometry, not assumed. A rectangular lattice would give only
  4 candidates.
* **Hull.** Tests are run on the *hull* $\bar B = \bigcup_M M B$, the blanket closed under all
  candidates, so that every candidate acts on the same pattern space.
* **Test.** For each $M$ we test $H_0$: $P(p)=P(Mp)$ for all patterns $p$. The image is cut into
  $8\times8$-site tiles with pattern-count vectors $c_t$, and the statistic is

  $$
  T = \sum_p \frac{(n_p-n_{Mp})^2}{n_p+n_{Mp}},\qquad n=\sum_t c_t .
  $$

  Under $H_0$, with tiles independent, applying $M$ to any subset of tiles leaves the joint law
  unchanged. Re-computing $T$ under random tile-wise flips (2000 draws) therefore gives an
  exact Monte-Carlo null, and $p=(1+\#\{T^*\ge T\})/(1+2000)$.
* **Accept and close.** Elements with $p>\alpha/7$ ($\alpha=0.05$) are accepted. We keep the largest subset of accepted
  elements that is closed under composition (a group $G$). The final blanket is $B$ closed
  under $G$ only. A symmetric interaction must have a symmetric blanket, which repairs a
  greedy selection that stopped after 3 of the 4 diagonals.
* **Calibration** (`results/discover.json`, and the 40-image check in `RESULTS.md`): no false rejection
  in 40 isotropic images; anisotropy $\delta w_x=0.4$ detected 10/10; $\delta w_x=0.2$
  only 1/10, which is the honest power limit for one 48×48 image.

---

## 6. Statistical distance, Fisher information and noise

### 6.1 Statistical distance is the Fisher–Rao distance
For $q=p+dp$,

$$
\sum_i\sqrt{p_iq_i} = \sum_i p_i\sqrt{1+\tfrac{dp_i}{p_i}}
\approx 1 - \frac18\sum_i\frac{dp_i^2}{p_i},
$$

because $\sum_i dp_i=0$. Then $\arccos(1-\varepsilon)\approx\sqrt{2\varepsilon}$ gives

$$
s(p,p+dp)\approx\frac12\sqrt{\sum_i\frac{dp_i^2}{p_i}} = \frac12\sqrt{\mathcal F(\theta)}\,|d\theta| .
$$

So $s$ is half the Fisher–Rao geodesic distance (Wootters' statistical distance), and its
square is locally quadratic in the parameter:

$$
s^2(\theta)\approx\tfrac14\,\mathcal F\,(\theta-\theta^*)^2 + s^2_{\rm floor}.
$$

This justifies the estimator: the vertex of a local quadratic fit of $s^2$ over the grid
(`inference.fit_params`; a 1-D parabola, or a 2-D quadric with a positive-definite Hessian).

### 6.2 Noise floor and the cost of extra bins
If $\hat p$ is estimated from $N_{\rm eff}$ independent observations, then
$\mathbb E[(\delta p_i)^2]\approx p_i(1-p_i)/N_{\rm eff}$, so

$$
\mathbb E\,s^2(\hat p,p)\approx \frac{K-1}{4N_{\rm eff}},
$$

where $K$ is the number of bins. A codebook with more bins than the physics needs raises the
floor and the variance of the estimate. That is why the symmetry merging matters (102 bins
instead of 512), and why the blanket must not be larger than necessary.

### 6.3 Distinguishability
For two parameter values $a,b$ and replicate images, define

$$
d'(a,b)=\frac{\overline{s}_{\rm between}(a,b)-\overline{s}_{\rm within}}{\operatorname{sd}(s_{\rm within})}.
$$

This is the separation of between-parameter distances from replicate-to-replicate
distances, in units of the replicate spread. We use it as the challenge's "distinguishability
of the system under choice of descriptors" (`results/distinguish.json`).

---

## 7. Unsupervised image → lattice
* **Lattice vectors.** These are the two shortest non-collinear peaks of the autocorrelation of the band-passed
  image, refined by least squares on local maxima: $\mathbf p\approx\mathbf o+i\mathbf a_1+j\mathbf a_2$.
* **Site intensity.** This is the matched-filter response: the image smoothed with a Gaussian of the peak width,
  minus a large-scale background, sampled at each lattice point. For white noise, the matched
  filter maximises the signal-to-noise ratio of the peak amplitude.
* **Species.** These come from a Gaussian mixture on the site intensities. The number of components is selected by BIC,
  so the method *finds* that there are two species. Labels are ordered by brightness.

Measured site error (`results/noise.json`): 0.02 % at noise 0.12, 3.4 % at 0.3, 12.9 % at 0.5.

---

## 8. Extensions

### 8.1 More than two species (K-species lattice gas)
Each site carries a label $s_i\in\{0,\dots,K-1\}$. The energy keeps the same form, a cost $w_\delta$ for every
unlike pair:

$$
E(s)=\sum_\delta w_\delta \sum_i [s_i\ne s_{i+\delta}] .
$$

Kawasaki swaps still conserve every composition $x_0,\dots,x_{K-1}$, so detailed balance (§2) is unchanged.
Patterns are written as numbers in base $K$. The centre plus 4 nearest neighbours give $K^5$ raw patterns.
For $K=3$, Burnside's lemma gives $(243+2\cdot 9+27+2\cdot 81+2\cdot 27)/8=63$ classes.

**Generalised CMH.** With one-hot vectors $e(\cdot)$ that drop the last category, the per-site score is

$$
u_i=\big(e(s_i)-\bar p_{k(i)}\big)\otimes\big(e(s_{i+\delta})-\bar q_{k(i)}\big)\in\mathbb R^{(K-1)^2},
$$

where $\bar p_k$ and $\bar q_k$ are the category frequencies of the centre and of the candidate inside stratum $k$.
Then $\sum_i u_i=\sum_k(O_k-E_k)$, the observed minus expected cell counts of the $K\times K$ table of stratum $k$. Under
$H_0$ (conditional independence),

$$
\operatorname{Var}\Big(\sum_i u_i\Big)=\sum_k \frac{n_k^2}{n_k-1}\,
\big(\operatorname{diag}\bar p_k-\bar p_k\bar p_k^{\!\top}\big)\otimes
\big(\operatorname{diag}\bar q_k-\bar q_k\bar q_k^{\!\top}\big),
$$

and $\chi^2=\big(\sum u\big)^{\!\top} V^{-1}\big(\sum u\big)\sim\chi^2_{(K-1)^2}$. For $K=2$ this reduces to the
CMH test of §4.2 without continuity correction. As in §4.4, we also compute $V$ from 8×8 tile sums of $u_i$
(robust to the overlap between neighbouring patterns) and keep the **smaller** of the two statistics.

### 8.2 Pooled-shell test
A symmetry-equivalent set of offsets (an *orbit*, e.g. the 4 diagonals) shares one coupling. Under the
alternative, the four score sums all shift in the same direction, so we test their **sum**:

$$
U_{\rm orbit}=\sum_{\delta\in\text{orbit}}\sum_i u_i^{(\delta)},\qquad
\chi^2=U_{\rm orbit}^{\top}\,\hat V_{\rm tile}^{-1}\,U_{\rm orbit}\sim\chi^2_{(K-1)^2}.
$$

Only the tile covariance is used, because the four terms are strongly correlated. Pooling four equal signals
multiplies the signal by 4. If the four noise terms were independent, the noise standard deviation would only
double, so χ² would grow up to 4×. Their positive correlation reduces this gain, but it remains large. This is why weak
diagonals ($|w_1|=0.15$) are found 7–8 times in 10 instead of 4–5. The test runs after the symmetry step
(it needs the orbits), and accepted orbits are added to the blanket.

### 8.3 Sufficient statistics: the smallest possible descriptor
For the energy of §8.1 the Gibbs distribution is an exponential family:

$$
P(s\mid w)=\frac1{Z(w)}\exp\Big(-\sum_{\text{orbits } o} w_o\,T_o(s)\Big),\qquad
T_o(s)=\sum_{\delta\in o}\sum_i[s_i\ne s_{i+\delta}].
$$

By the Fisher–Neyman factorisation, the vector $T=(T_o)$ is **sufficient**. Because the family is full rank, it is
also **minimal sufficient**: no smaller summary keeps all the information about $w$. The pattern histogram of
§3 contains $T$ (each $T_o$ is a linear function of it), but it also carries many bins that are pure noise.
Method `auto_suff` therefore uses the discovered orbits to compute $\phi_o=T_o/(\#\text{pairs})$, the
unlike-pair fraction per orbit. It fits $w$ by a Gaussian likelihood whose mean and covariance come from the
simulation library:

$$
\hat w=\arg\min_w\ (\phi-\mu_w)^{\top}\Sigma_w^{-1}(\phi-\mu_w)+\log\det\Sigma_w ,
$$

followed by the local quadratic refinement of `refine_grid`. With 2–3 numbers instead of 12–2862 bins, the
variance from empty or rare bins (§6.2) disappears. This matters most for $K=3$.

### 8.4 Pseudo-likelihood ("inverse Ising"), no simulations needed
The conditional distribution of one site given all others depends only on its blanket (§4.2). For $K=2$:

$$
\log\frac{P(s_i=1\mid s_{-i})}{P(s_i=0\mid s_{-i})}=b+\sum_\delta 2w_\delta\,s_{i+\delta}.
$$

Maximising $\sum_i\log P(s_i\mid s_{-i})$ (Besag's pseudo-likelihood) is therefore a **logistic regression** of
each site on its 12 candidate neighbours. Its coefficients estimate $2w_\delta$, and the estimator is consistent
as the image grows. An ℓ1 penalty, chosen by 5-fold cross-validated log-loss, sets the coefficients of
non-neighbours to zero. This is a second, independent way to discover the blanket (Ravikumar et al., 2010).
After selection we refit without penalty to remove the ℓ1 shrinkage. For $K>2$ the same idea becomes a
conditional-logit (multinomial) model:

$$
P(s_i=a\mid s_{-i})\propto\exp\Big(-\sum_\delta w_\delta\,[a\ne s_{i+\delta}]\Big),
$$

which is fitted by L-BFGS.

**Why it is biased on images.** The fit treats the detected labels as the true spins. A mis-classified fraction
$\varepsilon$ of sites acts like independent noise on the regressors, so the coefficients are **attenuated**
towards zero (errors-in-variables). Library-based methods do not suffer from this, because the library images
are passed through the same detector and so carry the same errors. This explains the large negative bias of
`pl` for $K=3$ (site accuracy ≈96.6 %) and its weaker accuracy even at $K=2$.

### 8.5 Cluster expansion with cross-validation
This is the alloy-theory approach (Sanchez–Ducastelle–Gratias). The descriptor is a vector of cluster correlations: the
unlike-pair fraction for each pair orbit, plus the triplet correlations of the small L-shaped and straight
three-site clusters. The candidate clusters are fixed in advance. *Which* clusters to keep is chosen by greedy
forward selection. The criterion is a 2-fold cross-validation error, computed by fitting library samples from one
half of the Monte Carlo runs using the other half as reference. Selection stops when the error improves by less
than 1 %. The difference from our method: cluster expansion chooses features by **prediction error on
simulations**, while ours chooses them by **conditional-independence tests on the one measured image**.
