# Literature review: attributing change in TEM image series (sample, instrument or beam)

Compiled 16 Dec 2026 from Valency MCP searches and the web, for Microscopy Hackathon 3, challenge 1.10 (TEM-view challenge 5). Each entry says **what we take from it**. Items marked [VERIFY] should be re-checked against the paper before being quoted numerically in the write-up.

## 0. Primary sources (read first)

- Challenge kit and data: [Advanced-EM/TEM-view-hackathon-2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026), `challenges/05-sample-instrument-beam/` (README, `baseline.py`, `score_origin.py`), notebook `notebooks/05_sample_instrument_beam.ipynb`.
- The simulator: [Advanced-EM/TEM-view](https://github.com/Advanced-EM/TEM-view), pinned commit `54f8bba11a448ea0872020695580ede2923d27b8`, cite as dos Reis, *Seeing with Electrons (TEM-view)*, [doi:10.5281/zenodo.24124292](https://doi.org/10.5281/zenodo.24124292). README facts relevant to us:
  - graphene knock-on above ~86 kV;
  - UiO-66 critical dose ~12 e⁻/Å² at 300 kV, falling as β² at lower kV, with high-order diffraction fading first;
  - proteins in ice lose fine detail after ~20 e⁻/Å² when cold;
  - critical dose ×3-4 at LN2 temperature.
  - `js/sim.js` has `critDose() = Dc300 · (β(kV)/β(300))² · radiolysisFactor(T)`, and `js/physics.js` gives per-specimen `Dc300`.
  - Public physics. Using it as a prior is fair ("knowing your materials is fair", challenge README), and must be declared.
- Hackathon license (kit `LICENSE.md`): we may run and modify TEM-view and publish our own code and results with attribution. We may **not** redistribute TEM-view as a whole, so do not vendor it into our repo.

## 1. Beam damage physics → features and priors

| Paper | What we take |
|---|---|
| Meyer et al., *Accurate measurement of electron beam induced displacement cross sections for single-layer graphene*, PRL 108, 196102 (2012). [arXiv:1203.2372](https://arxiv.org/abs/1203.2372) | Knock-on threshold of graphene ≈ 80-86 keV, with lattice vibrations needed to fit the cross section. **Prior: graphene at 80 kV ⇒ no knock-on beam damage; at 200 kV ⇒ damage expected at high dose rate.** |
| Chirita Mihaila, Susi, Kotakoski, *Influence of temperature on the displacement threshold energy in graphene*, Sci. Rep. (2019). [arXiv:1811.04011](https://arxiv.org/abs/1811.04011) | The threshold is a distribution, not a step, so near-threshold cases are soft. Use a smooth (logistic) prior in kV, not a hard rule. |
| Egerton, *Radiation damage to organic and inorganic specimens in the TEM*, Micron (2019). [PubMed 30684768](https://pubmed.ncbi.nlm.nih.gov/30684768/) · *Mechanisms of radiation damage in beam-sensitive specimens, 10-300 kV*, MRT (2012). [PubMed 22807142](https://pubmed.ncbi.nlm.nih.gov/22807142/) · Egerton, Li, Malac, *Radiation damage in the TEM and SEM*, Micron (2004). [PubMed 15120123](https://pubmed.ncbi.nlm.nih.gov/15120123/) | Radiolysis scales with **accumulated dose** (∝ 1/β² cross section), knock-on has a threshold energy, and metals and semiconductors (Au, Si, SrTiO₃) are radiolysis-resistant. **Feature: D/Dc, the cumulative dose divided by the specimen's critical dose at that kV.** |
| Grant & Grigorieff, *Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6*, eLife (2015). [PubMed 26023829](https://pubmed.ncbi.nlm.nih.gov/26023829/) | Damage fades **high spatial frequencies first**, with a resolution-dependent critical exposure Nₑ(k) [VERIFY the fitted formula]. **Feature: decay of power in high-k shells versus low-k shells as a function of cumulative dose.** Distinguishes beam (frequency-selective, progressive) from defocus (oscillatory change of Thon rings) and from drift (phase only). |
| Karuppasamy et al., *Radiation damage in single-particle cryo-EM: effects of dose and dose rate*, J. Synchrotron Rad. (2011). [PubMed 21525648](https://pubmed.ncbi.nlm.nih.gov/21525648/) · Chen et al., *A dose-rate effect in single-particle EM*, JSB (2008). [PubMed 17977018](https://pubmed.ncbi.nlm.nih.gov/17977018/) | Dose rate matters little beyond total dose for proteins. Model beam damage as a function of cumulative dose, not rate. |
| Brilot et al., *Beam-induced motion of vitrified specimen on holey carbon film*, JSB (2012). [PubMed 22366277](https://pubmed.ncbi.nlm.nih.gov/22366277/) | Real bio specimens also move under the beam. TEM-view does not model this (README: "what this data can't tell you"). Mention it as a limitation for the real-data claim. |
| Wang et al., *Real-space imaging of the molecular changes in MOFs under electron irradiation* (UiO-66, iDPC-STEM), ACS Nano (2023). [PubMed 36811555](https://pubmed.ncbi.nlm.nih.gov/36811555/) · Xu et al., *Unravelling nonclassical beam damage mechanisms in MOFs by low-dose EM*, Nat. Commun. (2025). [PubMed 39747904](https://pubmed.ncbi.nlm.nih.gov/39747904/) · Zhang et al., *Atomic-resolution TEM of beam-sensitive crystalline materials*, Science (2018). [PubMed 29348363](https://pubmed.ncbi.nlm.nih.gov/29348363/) | UiO-66 linkers degrade first, then the lattice amorphizes. Periodic contrast (Bragg peaks in the FFT) fades progressively. **Feature: Bragg-peak intensity versus frame.** |
| dos Santos, **dos Reis**, Dravid, *Physics-constrained learning of dose-dependent spectral degradation in MOFs from in situ low-loss EELS* (2026). [arXiv:2605.01697](https://arxiv.org/abs/2605.01697) | **The challenge author's own framing**: physics-constrained, dose-dependent degradation models for MOFs. Mirror it: fit a dose-parameterised decay model and report its parameters, not just a label. |

## 2. Instrument artifacts → features

| Paper | What we take |
|---|---|
| Vargas et al., *FASTDEF: fast defocus and astigmatism estimation*, JSB (2013). [PubMed 23261401](https://pubmed.ncbi.nlm.nih.gov/23261401/) · Mallick et al., *ACE: automated CTF estimation*, JSB (2005). [PubMed 15935913](https://pubmed.ncbi.nlm.nih.gov/15935913/) · Fernando & Fuller, *Determination of astigmatism in TEM images* (2007). [PubMed 17067820](https://pubmed.ncbi.nlm.nih.gov/17067820/) · Yan, Li, Jiang, *Real-time detection and single-pass minimization of objective lens astigmatism*, JSB (2016). [PubMed 27838367](https://pubmed.ncbi.nlm.nih.gov/27838367/) | A defocus step moves the Thon-ring zeros. An astigmatism step makes the rings elliptical: the anisotropy of the power spectrum appears or changes orientation. **Features per frame: radial PSD zero positions, angular anisotropy (ellipse fit or second angular harmonic of the PSD). A single step change across frames ⇒ instrument.** For amorphous content (graphene, ice), the kit also exposes `tem.fit_ctf_image(image, pixel_A, kV)`, TEM-view's own CTF fitter, which runs on any image. |
| Glaeser et al., *Defocus-dependent Thon-ring fading*, Ultramicroscopy (2021). [PubMed 33524638](https://pubmed.ncbi.nlm.nih.gov/33524638/) | Ring fading at high defocus is not damage. Don't confuse an envelope change after a focus step with beam-induced high-k loss: check whether the zeros moved. |
| Schaffer, Grogger, Kothleitner, *Automated spatial drift correction for EFTEM image series*, Ultramicroscopy (2004). [PubMed 15556698](https://pubmed.ncbi.nlm.nih.gov/15556698/) · Isakozawa et al., *High-precision drift correction for low-SNR EM images* (phase correlation), J. Electron Microsc. (2014). [PubMed 24827157](https://pubmed.ncbi.nlm.nih.gov/24827157/) · Lee, …, Ophus, *Universal drift correction for multidimensional scanning microscopy* (2026). [arXiv:2609.30866](https://arxiv.org/abs/2609.30866) | Use sub-pixel phase correlation with upsampling (Guizar-Sicairos style, `skimage.registration.phase_cross_correlation`) and windowing to avoid wrap-around. **For periodic lattices, search only within ± half a lattice period of the stage-predicted shift** (the stage log is accurate to ~0.02 nm). **Feature: measured minus logged displacement per frame = unlogged drift.** |
| Bárcena-González et al., *Correcting sample drift using Fourier harmonics*, Micron (2018). [PubMed 29705338](https://pubmed.ncbi.nlm.nih.gov/29705338/) | For crystals, drift shows up as a phase ramp on Bragg peaks: an alternative drift estimator that copes with periodicity. |
| Roccapriore, Creange, Ziatdinov, **Kalinin**, *Identification and correction of temporal and spatial distortions in STEM*, Ultramicroscopy (2021). [arXiv:2009.05635](https://arxiv.org/abs/2009.05635) | Kalinin group: PCA/GP on atomic trajectories to separate instrument distortion from material. Cite as precedent from the organizers' group. |
| Shigematsu & Sigworth, *Noise models and cryo-EM drift correction with a direct-electron camera*, Ultramicroscopy (2013). [PubMed 23748163](https://pubmed.ncbi.nlm.nih.gov/23748163/) · Afanasyev et al., *A posteriori correction of camera characteristics from large image data sets*, Sci. Rep. (2015). [PubMed 26068909](https://pubmed.ncbi.nlm.nih.gov/26068909/) · Sorzano et al., *Blind estimation of DED camera gain*, JSB (2018). [PubMed 29551714](https://pubmed.ncbi.nlm.nih.gov/29551714/) | Fixed-pattern noise (hot pixels, column gain) **stays in detector coordinates while the specimen moves**. **Test: compare the residual after registering in specimen coordinates with the residual in detector coordinates. A defect is consistent in detector coordinates across frames; a sharp atom column follows the stage.** This fixes the baseline's main failure (atoms flagged as hot pixels). |

## 3. Detecting change: statistics and temporal shape

| Paper | What we take |
|---|---|
| Killick, Fearnhead, Eckley, *Optimal detection of changepoints with a linear computational cost* (PELT), JASA (2012). [arXiv:1101.1438](https://arxiv.org/abs/1101.1438) | With 5 frames, use exact enumeration rather than PELT: compare "no change", "one step at frame k" (instrument) and "monotone or dose-proportional change" (beam) by BIC or likelihood ratio on per-step statistics. **The onset frame is the argmax step: bonus deliverable.** |
| Moeglein et al., *Applying shot boundary detection for automated crystal growth analysis during in situ TEM*, Adv. Struct. Chem. Imaging (2017). [PubMed 28261540](https://pubmed.ncbi.nlm.nih.gov/28261540/) | Precedent for treating in situ TEM changes as "shot boundaries": an abrupt change is an event. |
| Furnival, Leary, Midgley, *Denoising time-resolved microscopy image sequences with singular value thresholding*, Ultramicroscopy (2016). [PubMed 27262768](https://pubmed.ncbi.nlm.nih.gov/27262768/) | Low-rank structure of registered stacks: a sample-only series is rank ~1 plus Poisson noise after registration. **Feature: singular value spectrum of the registered overlap stack, normalised by the Poisson noise level.** |
| Mulvey et al., *Structural dissimilarity (DSSIM) for liquid-cell TEM videos*, Ultramicroscopy (2023). [PubMed 38056395](https://pubmed.ncbi.nlm.nih.gov/38056395/) | A simple, explainable per-frame dissimilarity curve. A good figure for the jury. |
| Wang, Zheng, He, Razi, *AtomDiffuser: time-aware degradation modeling for drift and beam damage in STEM* (2025). [arXiv:2508.10359](https://arxiv.org/abs/2508.10359) | **Closest ML prior art**: disentangles drift (affine) from beam-induced signal decay, trained on synthetic degradations. Our differences: three-way attribution including detector and optics, a Poisson-calibrated null, a stage log, and hidden-label validation. Cite it and position against it. |

## 4. Uncertainty and abstention ("where you can't tell")

| Paper | What we take |
|---|---|
| Angelopoulos & Bates, *A gentle introduction to conformal prediction*, (2021). [arXiv:2107.07511](https://arxiv.org/abs/2107.07511) | Split-conformal **prediction sets** calibrated on synthetic series and checked on dev. Report coverage and set sizes, and use "set size > 1" as the honest "not sure". The submission still needs one label; report the abstention analysis separately. |
| Ghosh, …, **Kalinin**, Ziatdinov, *Ensemble learning and iterative training (ELIT)*, (2021). [arXiv:2101.08449](https://arxiv.org/abs/2101.08449) | Kalinin group: ensembles for uncertainty and out-of-distribution shift between imaging conditions. Precedent for sim-to-experiment drift. |

## 5. Synthetic data, digital twins, sim-to-real

| Paper | What we take |
|---|---|
| Rangel DaCosta, Sytwu, Groschner, Scott, *A robust synthetic data generation framework for ML in HRTEM* (2023). [arXiv:2309.06122](https://arxiv.org/abs/2309.06122) | Simulated HRTEM training data transfers when noise, CTF and dose variability are randomised. **Domain-randomise generation (defocus, thickness, dose, defect strength) beyond the dev ranges.** |
| Pfeifer, Lupini, Hoglund, *A versatile generalized digital twin for Electron Microscopy* (2026). [arXiv:2607.29411](https://arxiv.org/abs/2607.29411) · van Hulst et al., *Bridging the sim-to-real gap in EM calibration via VAE-EM* (2026). [arXiv:2603.16549](https://arxiv.org/abs/2603.16549) · Weber et al., *Calibrating coordinate system alignment in STEM using a digital twin* (2024). [arXiv:2403.08538](https://arxiv.org/abs/2403.08538) | Digital twins as training and test beds. The jury will ask about the sim-to-real gap: report dev (hidden-generator labels) as the external test of a sim-trained model, and list what TEM-view does not model (charging, contamination, beam-induced motion, per-area dose). |
| Lynch et al., *Synthetic data and image-wide confidence scoring for domain-aware EM analysis*, npj Comput. Mater. (2025). [PubMed 40814355](https://pubmed.ncbi.nlm.nih.gov/40814355/) | Image-wide confidence scores trained on synthetic data. Supports the abstention story. |

## 6. Organizers' group (Kalinin) and the challenge author (dos Reis)

- **Kalinin group** on dynamics and beam-induced transformations:
  - Kalinin et al., *Unsupervised ML discovery of chemical and physical transformation pathways from imaging data* (2020). [arXiv:2010.09196](https://arxiv.org/abs/2010.09196)
  - Kalinin, Dyck, Jesse, Ziatdinov, *Exploring order parameters and dynamic processes in disordered systems via VAEs*, Sci. Adv. (2021). [arXiv:2006.10267](https://arxiv.org/abs/2006.10267)
  - Maksov et al., *Deep learning analysis of defect and phase evolution during electron beam induced transformations in WS₂*, npj Comput. Mater. (2019). [arXiv:1803.05381](https://arxiv.org/abs/1803.05381)
  - Vasudevan et al., *Mapping mesoscopic phase evolution during e-beam induced transformations via deep learning* (2018). [arXiv:1802.10518](https://arxiv.org/abs/1802.10518)
  - Roccapriore et al., *Dynamic STEM-EELS for single-atom and defect measurement during electron beam transformations*, Sci. Adv. (2024). [PubMed 39018401](https://pubmed.ncbi.nlm.nih.gov/39018401/)
  - Takeaway: the group values physics-aware, explainable ML on dynamic data and "beam as a tool". Frame our features as *physical order parameters of the series*.
- **Roberto dos Reis** (Northwestern; challenge author): 4D-STEM, physics-informed ML, automated EM, MOF beam damage (above), and TEM-view itself. Liu, …, dos Reis, …, *End-to-end automated segmentation framework for 4D-STEM*, M&M (2025). [PubMed 41092088](https://pubmed.ncbi.nlm.nih.gov/41092088/) · dos Reis et al., *Physics-informed neural networks for sparse strain-field reconstruction in 4D-STEM* (2026). [arXiv:2608.01601](https://arxiv.org/abs/2608.01601). He explicitly wants results that "flow back" into TEM-view (issues labelled "hackathon"): **file any simulator discrepancy we find** (for example a detector-defect statistic or a damage-kinetics oddity). This earns credit with the author-judge.

## 7. LLM and agent precedents (Anthropic prize framing)

- Wall, Pattison, Barnard, Ribet, Ercius, *TEM Agent: enhancing TEM with modern AI tools*, npj Comput. Mater. (2026). [arXiv:2511.08819](https://arxiv.org/abs/2511.08819)
- Du et al., *EAA: automating materials characterization with VLM agents*, npj Comput. Mater. (2026). [arXiv:2602.15294](https://arxiv.org/abs/2602.15294)
- Chowdhury, …, Vasudevan, Liu, *Self-driving microscopy with agents: progress and prospects* (ORNL, 2026). [ChemRxiv](https://doi.org/10.26434/chemrxiv.15011161/v1)
- Mandal et al., *Autonomous microscopy experiments through LLM agents* (2024). [arXiv:2501.10385](https://arxiv.org/abs/2501.10385)
- Liu, Checa, Vasudevan, *Language model for microscopy operation* (2024). [arXiv:2401.13803](https://arxiv.org/abs/2401.13803)

Gap we fill: these agents operate instruments. None is evaluated, with hidden labels, on the **diagnostic question "is this change real?"** against a strong non-LLM baseline. Our agent must be compared to (i) the rule pipeline and (ii) the trained classifier using identical tools, with ablations and repeated runs.

## 8. How this translates into a winning, publishable method

1. **Physics priors (declared, smooth, not hard-coded labels):** knock-on threshold (Meyer 2012), D/Dc from cumulative dose (Egerton; TEM-view's documented constants), and the material facts given in the README.
2. **Poisson-calibrated null test** after sub-pixel, lattice-aware registration to the stage log. "Sample" is the null hypothesis; everything else is a departure from it. Counts per pixel are given, so the null is parameter-free up to interpolation error, which we calibrate on synthetic sample-only series.
3. **Frame-of-reference test** (detector versus specimen coordinates) for fixed-pattern defects.
4. **Spectral signatures:** Thon-ring zeros and anisotropy (optics), high-k shell decay versus dose (beam, Grant & Grigorieff), and Bragg-peak decay (MOF, crystals).
5. **Temporal model selection:** none, step at k, or dose-proportional decay. This also gives the onset frame and the artifact subtype (bonus).
6. **Digital-twin training** with domain randomisation; **dev = external test** of the sim-trained model.
7. **Conformal abstention** and a **frames-needed curve**.
8. **A Claude agent** with the same tools, fairly compared.

A short paper is plausible if steps 2-6 hold up: "Attributing change in TEM series to specimen, instrument or beam with calibrated null tests and a digital twin".
