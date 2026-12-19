# Prior art

What other people have published on problems shaped like ours, and what to take from each.
Organised by the gap it closes, not by topic.

**Read-status honesty:** I read [RIXS-TMNRE], [STS-HAM], [TDBG-CNN] and the MIC-2024 write-up
in full. Everything else was found by search and is listed from its abstract/summary — verify
before building on it.

---

## 0. What actually wins this hackathon

Judging for edition 3 is a panel: presentations **17 Dec**, *"Judging Period: Dec 18 – Jan 2027"*,
awards January. It is not a leaderboard.

The 2024 placements ([write-up][MIC2024], [arXiv][MIC2024arx]):

| | project | method |
|---|---|---|
| 1st | GANder — ferroelastic/ferroelectric domains | image-to-image translation (GAN), AFM topography → piezoresponse |
| 2nd | AutoScriptCopilot | agentic state-machine workflow for TEM |
| 3rd | Structure discovery | image-to-graph model |
| Student Council | Reward-based segmentation | Pareto-front phase mapping |

**None won on a metric.** And in the organisers' own description of the 1st-place entry, a large
share of the text is its *failure mode* — oppositely polarised c-domains with identical tetragonal
distortions do not appear in the synthetic output. The winning entry documented where it breaks,
and the organisers highlighted exactly that.

→ This is why tasks 1 and 3 ("judged on the argument, not the numbers") are not side quests. The
challenge's own prompt is *"where does theory work, and where does it fail?"* — answer that
explicitly, in those words, with a figure.

---

## 1. Closest task analogues

### [TDBG-CNN] ML extraction of nematic order in twisted double-bilayer graphene
Same material family, same instrument, same inverse problem. CNN maps STM LDOS data →
microscopic model parameters.

- **12,000 synthetic images** from continuum-model calculations, parameters sampled over
  physically realistic ranges; 60/20/20 split. Gaussian noise added to synthetic data
  deliberately, to avoid overfitting and to test robustness.
- Architecture is small: Conv-Batch-MaxPool ×4, filters 16−32−32−16, flatten, dense + dropout.
  **This is a laptop-scale model** — confirms no GPU is needed anywhere in this challenge.
- Applied to real STM data (Rubio-Verdú et al.); predicted parameters were fed *back* through
  theory to regenerate LDOS maps and reproduce experimental features. **Posterior-predictive
  check as the validation story** — steal this wholesale for task 3.
- Limitations they report, all three of which we will hit:
  - single-energy maps were insufficient; multi-channel energy-dependent data was necessary
    → do not collapse the cascade, the ν-dependence carries the information;
  - agreement degraded at low filling → expect the same near ν = 0;
  - predictions exceeded measured values in that regime, attributed to "subtle differences
    between continuum-model calculations and experimental spectroscopy" → that is our IPT bias.

### [STS-HAM] Molecular Hamiltonian learning from setpoint-dependent STS
Trains entirely on theory spectra swept over realistic parameter ranges; maps 2D spectral images
(bias × setpoint) → Hamiltonian parameters.

- They **excise the bias window where their theory is known to be wrong** (±3 meV, Kondo physics
  the model lacks) rather than letting the fit absorb it.
- Parameters causing **direct spectral shifts** are most noise-resilient; fine spectral detail
  degrades first. Predicts θ is recoverable and ε is the hard one — which is exactly how the
  scoring tolerances are shaped (|Δθ| ≤ 0.02° is two grid steps, |Δε| ≤ 1 is one).

---

## 2. Gap A — the nuisance axes (our whole score)

### [RIXS-TMNRE] Posterior inference of Hamiltonian parameters from RIXS  ← read this one
2D spectroscopic map → 12 physical parameters, small simulation budget, instrumental nuisance.
Four results with ablations behind them:

| finding | their numbers | translation here |
|---|---|---|
| physics-informed tokenization beats generic encoders | column-ViT 0.060 coverage / 0.22 sharpness; row-ViT 0.077/0.38; flat MLP 0.077/0.34 | tokenize **by gate column** — each column is one filling ν, independently probing the cascade. Not by bias row |
| condition on the nuisance, then marginalise | `p(θ\|x) = ∫ q(θ\|x,σ) p(σ) dσ` | feed `AxisFit` as a *conditioning variable with its σ*, never as a fixed correction |
| TMNRE to concentrate a small budget | 8 rounds × 1000 sims truncate the prior, then 100k for the density estimator | our forward model is 3.5 ms — this is affordable |
| deep ensemble | coverage 0.060 → 0.054 | cheap points on the 2σ coverage metric |

Their low-dimensional summaries for the cheap rounds: PCA at 95 % variance (≤64 components)
concatenated with first and second moments of the loss profile across 10 slices.

**Their warning, which is a trap in our current plan.** They enforce `p(σ|x) = p(σ)` explicitly to
stop the network using the nuisance as *"a pressure-release valve for simulation deficiencies."*
If A hands C a point-estimated axis correction, IPT's model error gets absorbed into the fitted
calibration and we get a confident wrong answer. Condition and marginalise instead.

Also: [SBI-XRAY] (exact posteriors via dimension reduction + importance sampling) and
[SBI-QUANTUM] (NPE for quantum system inference) are the same recipe in two more domains.
[SBI-GUIDE] is the practical overview if anyone needs onboarding.

### The structural advantage nobody else may use
The forward model is **fully exposed and renders in 3.5 ms**. The baseline uses it to render 86
clean candidates and correlate. The published practice is to generate ~10⁵ (theory point ×
nuisance draw) pairs and train an amortised posterior — about one minute of CPU on 8 cores. That
converts "fit the axes" from estimation into marginalisation, and yields C's σ for free.

Generic competition evidence for the same move: the [cryo-ET Kaggle post-mortem][CRYOET] found
heavy augmentation had "dramatic impact," and that the hidden test distribution may not match
training. Here that is literal — the test set was regenerated from a secret seed on 15 Dec.

---

## 3. Gap B — interpolating a frozen 86-point grid

This is the irreducible core and SBI does **not** solve it. 86 samples must cover a continuous
3-parameter space, and `tbg-ipt` costs ~20 min per new cascade.

Two directions:

**Emulate the solver.** There is active work on ML surrogates for impurity spectral functions as
low-cost replacements for DMFT impurity solvers, and on neural/spectral operator surrogates that
learn parameter → spectrum maps and interpolate across function space ([OPSURR], [SPECEMU] for
non-linear 1D spectral emulation). Sparse-grid generalised polynomial chaos is the
no-optimisation option for interpolating between grid points. A surrogate trained on the 86
cascades turns the grid continuous and makes off-grid point estimates possible — which matters
because *near*-hit tolerance rewards landing inside a box, not on a node.

**Choose new points well.** If D does run the solver, pick targets by expected information gain
rather than by filling in a uniform mesh: sequential Bayesian experimental design for calibration
of expensive simulators ([SEQBOED]), and the SBI↔BOED bridge ([MI-BOED]). The cheap version is
Active-Learning-MacKay — fit a GP to the grid, compute each new cascade where posterior variance
is highest. Ten well-chosen cascades beat forty arbitrary ones, and that choice is itself a
defensible result for the task-3 writeup.

**Speed.** [DMFT-WARM] warm-starts charge-self-consistent DFT+DMFT from learned/retrieved
solutions. If applicable to `tbg-ipt`, warm-starting a new cascade from a converged neighbour
cuts the 20-minute cost materially.

---

## 4. Gap C — IPT is biased, and we know it

The challenge tells us: IPT narrows the pinned windows and moves the resets earlier relative to
the 11 CT-QMC references. That is textbook **model misspecification**, and there is a literature
on it specifically:

- [RNPE] Robust neural posterior estimation + statistical model criticism (NeurIPS 2022) — uses
  parameters to absorb misspecification, and gives a criticism test for *whether* you are
  misspecified.
- [ROBSTAT] Learning robust statistics for SBI under misspecification (NeurIPS 2023) — a
  regularised loss that penalises summary statistics which increase data/model mismatch.
  **This speaks directly to B's job:** choose cascade features that do not amplify IPT's bias.
- [RVNP] Robust variational NPE — importance-weighted autoencoder learning a robust posterior
  *and* an explicit error model for the simulation-to-reality gap. The closest thing to "learn
  the IPT→QMC correction and carry it as a term."
- [MITIGATE] Mitigating model misspecification in SBI — survey of the same problem.

→ Concrete repo consequence: **`realdata.qmc_bias()` feeds `inference`, not just the writeup.**
Regions where IPT disagrees with QMC should be down-weighted in the match, the way [STS-HAM]
excises its ±3 meV window. That is a cross-link between D and C that was not in the original plan.

---

## 5. TBG-specific odds and ends

- [TWIST-NOISE] Noise-resilient twist-angle characterisation in bilayer graphene.
- GAN+CNN twist-angle classification from Raman reports >99.9 % test accuracy on *angle ranges* —
  note that is coarse classification on a different observable, so it is not a comparable number
  to anything we will produce. Useful only as evidence that the GAN-augmentation trick travels.

---

## 6. What to actually do, in order

1. Read [RIXS-TMNRE] §methods and [TDBG-CNN]. Two papers, both short.
2. Tokenize features **per gate column** (B) — published ablation says this is worth real coverage.
3. Build the amortised path: 10⁵ nuisance-randomised renders → conditional estimator → marginalise
   over `AxisFit` with its σ rather than correcting by a point estimate (A + C).
4. Wire `qmc_bias()` into the likelihood as a down-weighting mask (D → C).
5. Posterior-predictive check as the task-3 figure: push fitted parameters back through theory and
   overlay on the real cascade ([TDBG-CNN]'s validation story).
6. Say plainly where it fails. Two prior editions suggest that is what the panel rewards.

---

## 7. What we could not find

- **No public solution to this challenge.** It launched 15 Dec 2026; there is no prior art specific
  to Cascade Hunters.
- **No published rubric for Hackathon 3.** The site points at a Miro board and Slack. The
  [Hackathon 2 submissions page][MIC2] lists 68 entries but shows no placements, so the "what wins"
  read above rests on the 2024 edition alone.
  → **Ask on Slack for the judging rubric on day 1.** Highest-value unknown, and it is a question,
  not work.

---

[MIC2024]: https://iopscience.iop.org/article/10.1088/2632-2153/ae1f5d
[MIC2024arx]: https://arxiv.org/pdf/2506.08423
[MIC2]: https://kaliningroup.github.io/mic_hackathon_2/submissions/
[TDBG-CNN]: https://pmc.ncbi.nlm.nih.gov/articles/PMC10435506/
[STS-HAM]: https://arxiv.org/html/2601.19371
[RIXS-TMNRE]: https://arxiv.org/html/2608.13848v2
[SBI-XRAY]: https://arxiv.org/pdf/2512.16709
[SBI-QUANTUM]: https://arxiv.org/html/2609.34995
[SBI-GUIDE]: https://arxiv.org/pdf/2508.12939
[CRYOET]: https://www.nature.com/articles/s41592-026-03198-4
[OPSURR]: https://arxiv.org/pdf/2610.18210
[SPECEMU]: https://arxiv.org/pdf/2607.04785
[DMFT-WARM]: https://arxiv.org/pdf/2512.25061
[SEQBOED]: https://arxiv.org/pdf/2305.16506
[MI-BOED]: https://arxiv.org/html/2502.08004
[RNPE]: https://papers.neurips.cc/paper_files/paper/2022/file/db0eac6747e3631eb91095cd76065611-Paper-Conference.pdf
[ROBSTAT]: https://proceedings.neurips.cc/paper_files/paper/2023/file/16c5b4102a6b6eb061e502ce6736ad8a-Paper-Conference.pdf
[RVNP]: https://arxiv.org/html/2509.05724
[MITIGATE]: https://arxiv.org/pdf/2507.03086
[TWIST-NOISE]: https://arxiv.org/pdf/2401.03371

---

## 8. The organiser's own public code

`github.com/anaderix` is Andrey Ustyuzhanin, who set this challenge. Nothing in his repos leaks a
solution — but two of them tell us what he values, and one states the thesis of our task 3 outright.

### [SPECTRO] `omniscale-ai/studio-kit-spectro` — read the README before writing task 3
From the challenge's own org. Apache-2.0. Its opening thesis:

> *"Fitting a curve is cheap. Deciding whether the resulting parameter means anything is the
> entire problem."*

Its three rules:

1. **No parameter without a verdict** — numbers must be defensible months later.
2. **No threshold without a calibration naming its scored quantity** — a threshold tuned on
   quantity A cannot be borrowed for quantity B.
3. **Biased and imprecise are different verdicts** — wrong models and noisy data need different
   remedies.

Parameters are classified *supported* / *provisional* / *refused*, with refused further split into
**biased**, **imprecise** or **unidentifiable**. The pipeline is
`DATASET → ARTEFACT-SCAN → FIT → VERDICT → FINDING`, with `CALIBRATION` feeding VERDICT.

The counter-case it ships is our situation exactly: an unmodelled relaxation biased a fitted
resistance by **~50 % while χ²ᵣ ≈ 1.1 and misfit ~0.5 %**. *"A wrong model does not always show in
the residual."*

Now re-read the challenge text with that in hand:

| studio-kit-spectro | Cascade Hunters |
|---|---|
| a wrong model does not show in the residual | *"IPT makes the pinned windows narrower and the resets earlier, so check against the QMC reference before you read ε off a fit"* |
| no threshold without a calibration naming its scored quantity | *"that comparison tests your fit; it is not an input to it"* (`twist_angle_deg`) |
| no parameter without a verdict | 2σ coverage is a scored metric |
| biased ≠ imprecise | a high-correlation match can be confidently wrong about ε |

**What to do with it.** Two things, one cheap and one that may decide the panel result:

- *Task 2:* the biased/imprecise split is directly about our σ. If IPT bias is present and we
  report a tight σ, we are "precise and wrong" and 2σ coverage collapses. The σ must carry the
  solver-bias term, not just the posterior width.
- *Task 3:* write the argument in this vocabulary — per-parameter verdict, biased vs imprecise
  named separately, every threshold stated with the quantity its calibration scored. It is the
  organiser's published epistemics applied to his own challenge.

### [SDRG] `anaderix/project-sdrg` — he has already built the gap-B surrogate
A **GNN surrogate for SDRG decimation rules**, trained on exact SDRG runs, replacing the expensive
exact calculation for disordered long-range spin chains.

Two things we take:
- it is evidence that a `tbg-ipt` surrogate (§3) is the kind of move he rates;
- the **validation pattern**: he compares ML-SDRG against exact SDRG on *entanglement entropy* —
  a physical observable — in both ground-state and finite-temperature regimes. Not on MSE.
  So validate any cascade surrogate on cascade features (pinned-window width, reset position),
  never on pixel error.

### Background worth knowing
`anaderix/mlhep2020-tasks` — he runs ML-in-High-Energy-Physics schools. HEP ML culture is
likelihood-free inference, nuisance parameters, and coverage. That is the whole design of this
challenge's scoring, and it explains why 2σ coverage is in the metric at all.

### [PHLOGISTON] `omniscale-ai/studio-kit-phlogiston`
House style for documenting a study: five artifact kinds (PLAN, DATASET, RUN, COMPARISON,
LITERATURE), gate scripts, append-only logs, and claims that fail validation if they *"lack a
quote or a location."* Not a method for us, but a decent shape for the submission writeup.

[SPECTRO]: https://github.com/omniscale-ai/studio-kit-spectro
[SDRG]: https://github.com/anaderix/project-sdrg
[PHLOGISTON]: https://github.com/omniscale-ai/studio-kit-phlogiston
