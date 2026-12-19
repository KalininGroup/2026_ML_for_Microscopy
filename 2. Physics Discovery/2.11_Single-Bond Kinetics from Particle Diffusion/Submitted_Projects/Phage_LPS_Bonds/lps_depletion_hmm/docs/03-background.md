# Background: biology, the generative model and the inference problem

What a team member needs to know to work on 2.11 without reading papers first. Sections 2–4 are
the working model; everything we build should be checkable against them. Statements marked
**(README)** come from the dataset README; statements marked **(our model)** are our
formalisation or inference and must be checked against the data.

## 1. Biology in five paragraphs

**Phages P22 and 9NA** are tailed bacteriophages that infect *Salmonella*; their tails differ
in morphology, but both recognise the host through tailspikes. Their first contact with the host is not a protein receptor but the
**O-antigen**: the long, repetitive polysaccharide chain of **lipopolysaccharide (LPS)** that
covers the outer membrane of Gram-negative bacteria.

Each particle carries **six tailspike proteins (TSPs)**, each a **trimer**. Tailspikes do two
things to the O-antigen: they **bind** it, and they **cleave** it (they are endoglycosidases).
Cleavage lets the phage "dig" through the glycan layer towards the membrane, where it can deliver
its genome. Not all six tailspikes need to be engaged at the same time (card).

**Bond pictures (README).** The dataset uses two counts of binding sites per particle:
N = 6 (one site per tailspike) and N = 18 (three binding pockets per trimeric tailspike). Which
one applies is given per condition (`max_multivalency`). Only conditions C01 (9NA) and C03 (P22)
use N = 18.

**The experiment.** LPS is incorporated into a **supported lipid bilayer (SLB)**: a fluid lipid
membrane on glass in which lipids, and LPS anchored through its lipid A, diffuse laterally.
Fluorescently labelled phages land on it, bind LPS and are tracked by single-particle tracking
(usually TIRF microscopy). A bound phage moves *with* the LPS molecules it holds, so its mobility
reports how many it holds.

**What the card says is observed.** Right after attachment particles are fast (one bond), they
then slow down (more bonds), and become fast again before detaching (bonds lost one by one, by
dissociation or by cleavage, until none is left). The task is to read that bond count back from
the motion and turn it into single-bond rate constants.

## 2. The generative model, written out

### 2.1 Bond dynamics of one particle (README)

State k ∈ {0, 1, …, N} = number of bonds. A continuous-time birth–death Markov chain:

| transition | rate (s⁻¹) | meaning |
|---|---|---|
| k → k + 1 | kon · (N − k) · c(t) | a free site binds an LPS |
| k → k − 1 | koff · k | a bond releases (LPS intact) |
| k → k − 1 | kdig · k | a bond is cleaved; that LPS is consumed |
| k = 0 | absorbing | the particle leaves; its track ends |

Down-steps therefore happen at total rate **kloss · k with kloss = koff + kdig**, and a single
down-step does not reveal which of the two channels caused it.

Each particle draws its own kon, koff, kdig "around the movie's values (about ±20 %)". The
distribution is not stated (uniform? log-normal?). The answer is the movie value.

**(our model)** At fixed c, the chain without absorption has a binomial stationary law
k ~ Bin(N, p), p = kon·c / (kon·c + kloss). With absorption at 0 the relevant object is the
quasi-stationary distribution and the first-passage time to 0 (the track lifetime). Bonds change
one at a time, so a track that starts at landing starts at k = 1 and a track that ends by
detachment ends at k = 1 (the teammate slides state this too). `examples_bonds/` confirms it for
95–99.5 % of track starts and 87–95 % of the track ends before the last frame; the exceptions
are mostly k = 2, because at dt = 1 s two events can fall within one frame ([`02-dataset.md`](02-dataset.md#verified-structure-15-december-2026)).

### 2.2 LPS depletion c(t) (README + our model)

c is the LPS concentration **relative to the start of the movie** (c(0) = 1) and falls as
particles digest LPS. Each cleavage uses up one LPS, so, if L0 is the initial number of free
LPS in the field and B(t) the total number of bonds held by **all** particles on the surface
(labelled or not),

    dc/dt = − kdig · B(t) / L0          (our model; mean-field, spatially uniform)

**(our model)** Only a random subset of particles is labelled (`label_fraction`), so
B(t) ≈ B_obs(t) / label_fraction in expectation. L0 should scale with `rel_lps_conc` (and the
field area, which is 100 µm × 100 µm in every condition). Whether the simulator also lets bound
LPS (not cleaved) count against c is not stated.

### 2.3 Landing (README)

New particles land during the whole movie "at a rate proportional to the particle concentration
and the LPS concentration" → **(our model)** landing rate ∝ rel_particle_conc · rel_lps_conc · c(t).
If so, the **decline of the landing rate over the movie is a second, independent readout of c(t)**.

### 2.4 Motion (README + our model)

- k = 1: the README says the particle moves with the mobility of one LPS anchor (D_anchor,
  µm²/s). **Measured on 15 December: the observed D(1) is about 0.8·D_anchor**, and the ladder is
  D(k) = D_anchor/(k + δ) with δ ≈ 0.25 (probe value; 0.226 pooled in the WP2 fit, and fitted
  per movie since v2) — friction that adds per bond plus a constant term. See
  [`07-model-and-methods.md`](07-model-and-methods.md), § 1, and items 11–12 of
  [`02-dataset.md`](02-dataset.md#verified-structure-15-december-2026).
- k > 1: "several bonds slow it further". The form of D(k) is **not given**. Candidates:
  - **free-draining (Rouse-like):** each anchor adds the drag of one lipid anchor, so
    D(k) = D_anchor / k. This is what tethered-vesicle experiments on SLBs report to first
    order (Block et al. 2016; Müller et al. 2019).
  - **Saffman–Delbrück-like:** for a compact cluster the drag grows only logarithmically with
    the cluster radius, so D(k) would fall much more slowly than 1/k.
  - **Measure it:** `examples_bonds/` gives the true k at every position. A first, simple
    estimate (setup session, three movies) gives D(k)·k rising from ≈ D(1) at k = 1 to
    ≈ 1.15–1.25 · D(1) at k = 6, well described by **D(k) = D(1) / (1 + β (k − 1)) with
    β ≈ 0.8** — between free-draining and Saffman–Delbrück. Preliminary: see
    [`02-dataset.md`](02-dataset.md#verified-structure-15-december-2026), item 8.
- **Wobble:** the particle "wobbles around its anchors". Model it as a fast confined (Ornstein–
  Uhlenbeck) motion of the tracked centre around the anchor point. If its relaxation is much
  faster than dt it acts like extra, uncorrelated positional noise σ_w², possibly smaller for
  larger k (more tethers, stiffer).
- **Localisation noise** σ_loc: two levels (`noise = standard` / `high`, only C05 is high).

Observed position = anchor position (2D Brownian with D(k(t))) + wobble + localisation noise.

**Update, 15 December (planning session).** The working model is now M1 in
[`07-model-and-methods.md`](07-model-and-methods.md): the ladder above, a mobility scale per
particle (sd ≈ 13 %), white positional noise of 0.0002–0.006 µm² depending on the movie, frames
missing at random with a per-movie probability, and no detectable slow wobble at dt = 1 s.

## 3. Separating koff from kdig

This is the conceptual core of the kinetics task.

1. **From single tracks** (once k(t) is inferred) one gets, by maximum likelihood on the
   birth–death chain,

       kon·c (effective)  = (number of +1 steps) / Σ_t (N − k_t)·dt
       kloss = koff + kdig = (number of −1 steps) / Σ_t k_t·dt

   using the time-resolved version for kon (exposure weighted by c(t)). Only kloss is visible
   per track.
2. **From the whole movie**, kdig is what makes c(t) fall. If kdig = 0, the up-rate kon·c(t) and
   the landing rate stay constant over the hour; if kdig > 0 they decay, and the decay follows
   ∫ B(t) dt. Fitting kon and the decay constant λ = kdig / L0 to the timing of +1 steps (and of
   landings) gives λ; then **kdig = λ · L0**, and **koff = kloss − kdig**.
3. **L0 is unknown.** It can be calibrated with `examples_kinetics/` (true kdig for two movies
   with kdig > 0, conditions C09 and C06) under the assumption L0 ∝ rel_lps_conc, and checked for
   consistency across conditions. This is an assumption to validate, not a fact.
4. **Decision kdig = 0.** Because the score is a log error with a 1e-4 floor, the call between
   "no depletion" and "some depletion" is worth up to ~2 log10 units per movie. Use a proper test
   (likelihood ratio of c ≡ 1 against the depletion model) and calibrate its threshold on the
   examples and on simulations; C12 is the known kdig = 0 example.

Conditions are designed to help: particle concentration (C07/C14 low, C02/C13/C15 high) and LPS
concentration (C08 high, C15 low) change how fast LPS is depleted, and frame time (C10 0.2 s,
C11 5 s) changes the temporal resolution.

## 4. Reading bonds from motion

### 4.1 How much information is there per frame?

Per axis, a displacement over one frame has variance

    Var(Δx) = 2·D(k)·dt + 2·σ²        (σ² = σ_loc² + σ_w², ignoring motion blur)

and successive displacements are anti-correlated, Cov(Δx_i, Δx_{i+1}) = −σ². This negative lag-1
covariance is how σ² can be estimated from the tracks themselves (Vestergaard et al. 2014).
Example: with D_anchor ≈ 0.5 µm²/s and dt = 1 s, one frame at k = 1 moves ≈ 1 µm per axis
(rms); under D ∝ 1/k a frame at k = 6 moves ≈ 0.41 µm. A single displacement hardly
distinguishes k = 5 from k = 6 (a 17 % change in D); tens of frames do. Dwell times at the
example rates are tens of seconds, i.e. tens of frames at dt = 1 s, so a **hidden Markov model
(HMM)** is the natural tool.

### 4.2 The HMM we expect to need (our model)

The specification that is actually built is § 3–5 of
[`07-model-and-methods.md`](07-model-and-methods.md); it differs from the sketch below in three
points: emissions sit on steps with a bridge-averaged variance, particle mobility scales are
marginalised, and the fit maximises the likelihood directly because plain EM is too slow.

- Hidden state k ∈ {1, …, N} per frame (k = 0 is never observed: the track has ended).
- Transitions: tri-diagonal generator Q(t) with the rates of § 2.1, discretised **exactly**
  as P = exp(Q·dt) (needed at dt = 5 s, where several events can fall inside a frame; the
  first-order approximation is fine only at dt = 0.2 s).
- Emissions: Gaussian displacements with variance 2·D(k)·dt + 2σ², with the lag-1
  anti-correlation handled either by modelling positions (a linear-Gaussian state-space model per
  k) or by an approximation that is checked on `examples_bonds/`.
- Boundary conditions: k = 1 at the first frame if the track starts after frame 0 (landing);
  k = 1 at the last frame if the track ends before the last frame of the movie (detachment);
  free otherwise (censored).
- Decoding: posterior per position by forward–backward; report the **mode** (maximises the
  exact-match score) or the **median** (minimises absolute error). Viterbi gives the single
  most likely path, useful for counting events.
- Parameters: D_anchor, D(k) shape, σ² per movie; kon·c(t), kloss per movie (with the ±20 %
  particle spread as a nuisance), fitted by EM or direct likelihood over all tracks of a movie.

### 4.3 Alternatives

- **Change-point detection + per-segment D estimation**, then quantisation to the D(k) ladder.
  Simpler, but it throws away the ±1 constraint and the kinetics prior.
- **Simulation-based learning.** Build a simulator of § 2 matched to the examples, train a
  per-position classifier (1D CNN / bi-LSTM / transformer over displacements) and a per-movie
  regressor or posterior estimator for (kon, koff, kdig, D_anchor). Powerful, but only as good as
  the simulator; the two example sets are the check. The AnDi challenges (Muñoz-Gil et al. 2021, and the 2024
  edition on changes of diffusive state) benchmark exactly this family of methods.

## 5. Pitfalls and biases to keep in mind

| Pitfall | Effect | Handling |
|---|---|---|
| Localisation noise and wobble | inflate apparent D of slow (high-k) states; high k is underestimated | model σ² explicitly; estimate from lag-1 covariance; check by k in `examples_bonds/` |
| Motion blur (unknown exposure) | lowers apparent σ², biases short-lag MSD | note as unknown; check residuals |
| Right censoring at the movie end | tracks alive at the end do not end at k = 1 and their last down-step is unseen | treat end-of-movie as censoring, not detachment |
| Left censoring at t = 0 | if particles are already bound at frame 0, their first k is not 1 | check how many tracks start at frame 0 |
| Field edges | a track may end by leaving the 100 µm field, not by detaching | check end positions near the border |
| Label fraction | depletion is driven by all particles, not only the tracked ones | scale B(t) by 1 / label_fraction |
| Per-particle rate spread (±20 %) | track-pooled MLEs are exposure-weighted means | small on a log scale; check on simulations |
| Long-track selection | long tracks over-represent high-kon / low-kloss particles | use per-event MLE on all tracks, not per-track averages |
| dt = 5 s (C11) | several events per frame; within-frame state mixing | exact matrix exponential; mixture emissions |
| N = 18 (C01, C03) | 18 states, tiny D steps at high k | lean on the kinetic prior; expect lower exact-match scores |
| Same known settings, different hidden rates (C04/C09/C12) | condition-level pooling would be wrong | estimate every movie on its own; pool only as a prior |
| Leakage | the examples are from C09/C12/C06; tuning on them and reporting them as "validation" overstates accuracy | keep a simulation-based validation set as well |

## 6. Glossary

| Term | Meaning here |
|---|---|
| LPS | lipopolysaccharide; lipid A anchor + core + O-antigen chain |
| O-antigen | the outer repetitive polysaccharide of LPS, the phage's first receptor |
| TSP | tailspike protein; trimeric; binds and cleaves O-antigen |
| SLB | supported lipid bilayer |
| k, N | current and maximum number of bonds |
| kon | s⁻¹, binding rate per free site at c = 1 |
| koff | s⁻¹ per bond, release without cleavage |
| kdig | s⁻¹ per bond, cleavage (digestion) of the bound LPS |
| kloss | koff + kdig, total per-bond loss rate (our notation) |
| c(t) | LPS concentration relative to the start of the movie |
| D_anchor | µm²/s, diffusion coefficient with one bond |
| D(k) | diffusion coefficient with k bonds (form to be measured) |
| σ_loc, σ_w | localisation noise and wobble amplitude, µm (our notation) |
| label_fraction | fraction of particles that are labelled and hence tracked |
| HMM | hidden Markov model |
| MSD | mean squared displacement |
| CVE | covariance-based estimator of D and σ² (Vestergaard et al. 2014) |

## 7. References

Method references we rely on. They were cited from memory and **not re-checked in this
session**; verify a reference before quoting it in the summary.

- Persson F., Lindén M., Unoson C., Elf J. (2013). Extracting intracellular diffusive states and
  transition rates from single-molecule tracking data. *Nature Methods* 10, 265–269 (vbSPT).
- Vestergaard C. L., Blainey P. C., Flyvbjerg H. (2014). Optimal estimation of diffusion
  coefficients from single-particle trajectories. *Physical Review E* 89, 022726 (CVE).
- Michalet X. (2010). Mean square displacement analysis of single-particle trajectories with
  localization error. *Physical Review E* 82, 041914.
- Berglund A. J. (2010). Statistics of camera-based single-particle tracking. *Physical Review E*
  82, 011917 (motion blur).
- Block S., Zhdanov V. P., Höök F. (2016). Quantification of multivalent interactions by
  tracking single biological nanoparticle mobility on a lipid membrane. *Nano Letters* 16,
  4382–4390.
- Müller M. et al. (2019). Mobility-based quantification of multivalent virus–receptor
  interactions: new insights into influenza A virus binding mode. *Nano Letters* 19, 1875–1882.
- Saffman P. G., Delbrück M. (1975). Brownian motion in biological membranes. *PNAS* 72,
  3111–3113.
- Gillespie D. T. (1977). Exact stochastic simulation of coupled chemical reactions. *Journal of
  Physical Chemistry* 81, 2340–2361.
- Rabiner L. R. (1989). A tutorial on hidden Markov models and selected applications in speech
  recognition. *Proceedings of the IEEE* 77, 257–286.
- Muñoz-Gil G. et al. (2021). Objective comparison of methods to decode anomalous diffusion.
  *Nature Communications* 12, 6253 (AnDi 1). A second AnDi challenge (2024) targeted changes of
  diffusive state along trajectories.
- Broeker N. K., Barbirz S. (2017). Not a barrier but a key: how bacteriophages exploit host's
  O-antigen as an essential receptor to initiate infection. *Molecular Microbiology* 105, 353–357.
- Steinbacher S. et al. (1994). Crystal structure of P22 tailspike protein: interdigitated
  subunits in a thermostable trimer. *Science* 265, 383–386.
