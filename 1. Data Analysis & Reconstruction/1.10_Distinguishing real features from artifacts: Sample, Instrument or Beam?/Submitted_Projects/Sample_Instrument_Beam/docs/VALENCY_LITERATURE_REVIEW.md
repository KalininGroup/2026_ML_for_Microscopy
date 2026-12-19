# Literature review and reference verification (publication window 2022–2026)

Challenge 1.10 (TEM-view Hackathon 2026): *Sample, instrument or beam?* Phase 3B research paper support.
Review date: 18 December 2026. Mandatory publication window: **1 January 2022 – 18 December 2026, inclusive.**

## 1. Search tool actually used (important disclosure)

The project brief asked for the **Valency MCP** literature-search tool. **Valency MCP was not available in this
working session**: no Valency tool or MCP server was registered, and a tool-registry search for "valency" returned
nothing. No Valency queries were therefore run, and this review does not claim any.

The searches were run with the general web-search tool. Every selected paper was then verified against
authoritative metadata:

- **Crossref** REST API (`api.crossref.org/works/<DOI>`): title, authors, venue, volume, pages, online-first,
  print and posted dates, and record type;
- **DOI resolution** (`https://doi.org/<DOI>`);
- official pages for non-DOI items (GitHub for the challenge kit; PyPI for the software release date).

The verification is scripted and re-runnable:

```bash
python -m src.phase3b.verify_references      # reads docs/references/references.json
                                             # writes docs/references/verified_references.json
```

The script fails if a title does not match Crossref, or if the earliest public date (online-first, print or
posted) falls outside 2022-01-01 to 2026-12-18. **All 22 bibliography items passed.** Some publishers (RSC, IUCr,
Science, T&F) return HTTP 403 to scripted DOI requests. For these, the DOI is confirmed by the Crossref record
itself (status 200, matching title).

## 2. Queries executed

Web-search tool, standard mode. Search engines do not support hard year filters, so years were put in the query
text and the window was enforced afterwards with Crossref dates.

**Round 1 (superseded).** These queries were run before the 2022–2026 rule was issued and targeted foundational
papers (1927–2018). Every reference they produced has been **removed** from the bibliography (see §5).
1. Egerton radiation damage in the TEM and SEM Micron 2004
2. Guizar-Sicairos efficient subpixel image registration algorithms Optics Letters 2008
3. Varma Simon bias in error estimation when using cross-validation for model selection BMC Bioinformatics
4. Meyer accurate measurement of electron beam induced displacement cross sections single-layer graphene PRL 2012
5. Savitzky image registration of low signal-to-noise cryo-STEM data Ultramicroscopy 2018
6. Zhang atomic-resolution TEM of electron beam-sensitive crystalline materials Science 2018 MOF
7. Rohou Grigorieff CTFFIND4 fast and accurate defocus estimation
8. Li Mooney electron counting and beam-induced motion correction Nature Methods 2013
9. Ledoit Wolf well-conditioned estimator for large-dimensional covariance matrices
10. Ojala Garriga permutation tests for studying classifier performance
11. Grant Grigorieff measuring the optimal exposure for single particle cryo-EM
12. Anscombe transformation of Poisson binomial and negative-binomial data Biometrika 1948
13. Wilson 1927 probable inference law of succession statistical inference JASA
14. Cawley Talbot 2010 on over-fitting in model selection and subsequent selection bias

**Round 2 (the 2022–2026 window), by research theme.**

| # | Query | Theme |
|---|---|---|
| 15 | electron beam damage transmission electron microscopy review radiolysis knock-on 2023 | Beam damage |
| 16 | low-dose transmission electron microscopy metal-organic frameworks beam sensitivity review 2023 2024 | Beam damage (MOF) |
| 17 | Kalinin machine learning in scanning transmission electron microscopy Nature Reviews Methods Primers 2022 | Automated TEM interpretation |
| 18 | Kapoor Narayanan leakage and the reproducibility crisis in machine-learning-based science Patterns 2023 | Robust validation |
| 19 | Bates Hastie Tibshirani cross-validation what does it estimate and how well does it do it JASA | Robust validation |
| 20 | drift correction image registration in situ TEM image series low signal-to-noise 2022 2023 2024 | Registration / drift |
| 21 | beam-induced motion correction cryo-EM movie frames 2023 2024 method paper | Motion compensation |
| 22 | machine learning in situ TEM time series analysis automated detection of structural change 2023 2024 | Temporal / time-resolved TEM |
| 23 | radiation damage TEM dose rate beam-sensitive specimens review 2022 Ultramicroscopy OR Micron OR "Microscopy and Microanalysis" | Beam damage |
| 24 | small data machine learning materials science npj Computational Materials 2023 review | Small-data ML |
| 25 | physics-informed machine learning electron microscopy review 2023 2024 domain knowledge features | Physics-informed ML / features |
| 26 | direct electron detector artifacts defective pixels electron counting TEM 2022 2023 paper | Detector artefacts |
| 27 | Poisson noise low-dose TEM image denoising shot noise 2022 2023 2024 Ultramicroscopy | Noise statistics |
| 28 | spatial cross-validation grouped leave-cluster-out generalization materials machine learning 2022 2023 out-of-distribution | Specimen-level generalisation |
| 29 | automated aberration correction autofocus astigmatism machine learning TEM 2023 2024 | Instrument artefacts |
| 30 | electron beam damage graphene 2D materials in situ TEM knock-on threshold 2022 2023 2024 study | Beam damage (graphene) |
| 31 | Egerton 2023 OR 2024 radiation damage electron microscopy dose rate mechanisms paper | Beam damage |
| 32 | Unbend correction of local beam-induced sample motion cryo-EM 3D spline eLife published year | Motion compensation |
| 33 | in situ TEM video drift correction cross-correlation automated pipeline 2023 2024 Microscopy and Microanalysis | Drift correction |
| 34 | deep learning electron microscopy classification limited training data simulated images 2023 2024 npj Computational Materials TEM | Classification / simulated data |
| 35 | electron beam damage cryo-EM radiation damage dose-dependent loss high-resolution 2022 2023 study | Beam damage (biological) |
| 36 | REFORMS reporting standards machine learning based science Science Advances 2024 | Reporting standards |

Candidates were then resolved to DOIs with Crossref bibliographic queries (17 title queries) and verified as in §1.

## 3. Findings by theme

**Beam-induced damage and structural evolution.** Recent reviews of metal–organic frameworks agree on three points
[Liang2024; Zhan2024]:
- MOFs are among the most electron-beam-sensitive crystalline materials.
- Their damage is dominated by radiolysis rather than knock-on displacement, so lowering the accelerating voltage
  does not by itself protect them [Liang2024].
- Crystallinity is lost progressively as cumulative dose grows, which is why low-dose acquisition, direct
  detectors and dose-efficient processing are required [Zhan2024].

For organic and biological specimens, damage limits the attainable resolution as a function of dose
[Egerton2024; EgertonNave2026]. It proceeds in stages, with high-resolution information lost first
[Xue2022]. Measured damage thresholds depend on how damage is assessed [Shi2022].

*Relevance:* the physical signature of the `beam` class is change that accumulates with exposure time. The
README's "UiO-66 (mof) is always beam" is consistent with this literature. The progressive-change features
(`progressive_model_gain`, `end_to_adjacent_ratio_log`) are a direct encoding of cumulative-dose damage.

**Microscope, detector and acquisition artefacts.**
- Focus and astigmatism drift is a routine instrument-state change. It is now corrected automatically with
  learned estimators [Schubert2024], which supports treating abrupt focus/astigmatism steps as `instrument`.
- Electron-counted images obey Poisson statistics, and dedicated Poisson-noise models remain an active
  research topic [Kusumi2024]. This justifies normalising frame differences by the propagated Poisson variance
  rather than by an empirical Gaussian noise level.
- No 2022–2026 peer-reviewed paper specifically characterising stuck or hot pixels in TEM direct detectors
  was found and verified (query 26 returned only older or off-topic work and a 2025 preprint that was not
  selected). The detector-fixed defect feature is therefore justified by the challenge README's description,
  not by a citation.

**Registration, drift correction and motion compensation.**
- Beam-induced specimen motion and bending within multi-frame exposures is still corrected by full-frame
  alignment followed by local (patch or spline) models [Kong2026]. This is the multi-frame analogue of our
  stage-guided registration.
- No 2022–2026 peer-reviewed paper on low-SNR drift correction for TEM image series was verified (queries 20
  and 33 returned pre-2022 work, patents and unselected preprints). The registration method (Gaussian
  pre-smoothing, residual minimisation near the logged stage prediction) is therefore described fully in the
  paper rather than attributed to a reference.

**Temporal and multi-frame analysis; physics-informed ML.**
- Theory-enhanced ML has been used to track beam- and stimulus-driven structural evolution in real time from
  time-resolved TEM spectroscopy [Hollenbach2024].
- Reviews of ML in (S)TEM emphasise automated interpretation and the integration of physical knowledge
  [Kalinin2022; Botifoll2022].

Our approach encodes physics as explicit, label-free features (the step-versus-progressive structure of the
10-pair change matrix) rather than as network constraints. That choice is driven by the 30-case training set.

**Automated TEM image classification and simulated data.**
- Classifiers trained only on simulated images can recognise structure in experimental data, but they need
  uncertainty estimates [Leitherer2023].
- How simulated training data are generated controls generalisation [RangelDaCosta2024].

*Relevance:* the TEM-view data are simulated, so performance here is not evidence of experimental performance
(paper Limitations).

**Small-data ML and specimen-level generalisation.**
- In small-data regimes, informative features and careful modelling matter more than model capacity
  [Xu2023].
- Random splits overestimate out-of-distribution performance, and grouped hold-outs give harder, more honest
  estimates [Li2023; Witman2025]. This directly motivates our leave-one-specimen-out and
  leave-two-specimens-out protocols.

**Robust validation and reporting.**
- Cross-validation estimates the average error of the *procedure* over training sets, naive CV intervals
  under-cover, and nested CV restores approximately nominal coverage [Bates2024].
- Leakage, including leakage through model selection and pre-processing, is widespread in ML-based science
  [KapoorNarayanan2023]. REFORMS gives a reporting checklist [Kapoor2024].

These motivate nested model selection, in-fold pre-processing, spy-estimator leakage tests, and reporting the
selection procedure (not the selected model) as the headline.

## 4. Reference verification table

All dates are from Crossref, except the two non-DOI items. "First public" is the earliest of the online-first,
print and posted dates. Status is the Crossref record type (`journal-article` = peer reviewed). No preprints were
selected.

| Paper | Publication Year | Peer Reviewed / Preprint | DOI or Official URL | Verified | Research Relevance |
|---|---|---|---|---|---|
| Kalinin S. V. et al. Machine learning in scanning transmission electron microscopy. *Nat. Rev. Methods Primers* 2, 11 | 2022 (online 2022-03-03) | Peer reviewed | https://doi.org/10.1038/s43586-022-00095-w | Yes (Crossref, DOI 200) | ML for automated (S)TEM interpretation |
| Botifoll M., Pinto-Huguet I., Arbiol J. Machine learning in electron microscopy for advanced nanocharacterization. *Nanoscale Horiz.* 7, 1427–1477 | 2022 | Peer reviewed | https://doi.org/10.1039/D2NH00377E | Yes (Crossref) | ML for EM, domain knowledge, practical guidance |
| Liang Y., Zhou Y. Low-dose electron microscopy imaging for beam-sensitive metal–organic frameworks. *J. Appl. Cryst.* 57, 1270–1281 | 2024 (online 2024-09-05) | Peer reviewed | https://doi.org/10.1107/S1600576724007192 | Yes (Crossref) | MOF beam damage: radiolysis, cumulative dose |
| Zhan Z. et al. Atomic-level imaging of beam-sensitive COFs and MOFs by low-dose electron microscopy. *Nanoscale Horiz.* 9, 900–933 | 2024 | Peer reviewed | https://doi.org/10.1039/D3NH00494E | Yes (Crossref) | Low-dose imaging, detectors, processing |
| Egerton R. F. Voxel dose-limited resolution for thick beam-sensitive specimens imaged in a TEM or STEM. *Micron* 177, 103576 | 2024 (issue 2024-02) | Peer reviewed | https://doi.org/10.1016/j.micron.2023.103576 | Yes (Crossref, DOI 200) | Dose limits information from beam-sensitive specimens |
| Egerton R. F., Nave C. Damage-limited resolution for X-ray and electron microscopy of organic specimens. *Acta Cryst. D* 82, 471–483 | 2026 (online 2026-04-10) | Peer reviewed | https://doi.org/10.1107/S2059798326002445 | Yes (Crossref) | Radiation damage of organic/biological specimens |
| Xue H. et al. Cryo-electron tomography related radiation-damage parameters for individual-molecule 3D structure determination. *Front. Chem.* 10, 889203 | 2022 (online 2022-08-30) | Peer reviewed | https://doi.org/10.3389/fchem.2022.889203 | Yes (Crossref, DOI 200) | Progressive, dose-dependent damage of biomolecules |
| Shi D., Huang R. Analysis and comparison of electron radiation damage assessments in Cryo-EM by SPA and MicroED. *Front. Mol. Biosci.* 9, 988928 | 2022 (online 2022-10-05) | Peer reviewed | https://doi.org/10.3389/fmolb.2022.988928 | Yes (Crossref, DOI 200) | Quantifying cumulative-dose damage |
| Kong L., Zottig X., Elferich J., Grigorieff N. Unbend, correction of local beam-induced sample motion in cryo-EM images using a 3D spline model. *eLife* 14, RP109119 | 2026 (Crossref record 2026-04-30; eLife reviewed-preprint model, vol. 14) | Peer reviewed (eLife assessed reviewed preprint, version of record) | https://doi.org/10.7554/eLife.109119 | Yes (Crossref, DOI 200) | Beam-induced motion; multi-frame alignment |
| Schubert P. J., Saxena R., Kornfeld J. DeepFocus: fast focus and astigmatism correction for electron microscopy. *Nat. Commun.* 15, 948 | 2024 (online 2024-01-31) | Peer reviewed | https://doi.org/10.1038/s41467-024-45042-3 | Yes (Crossref, DOI 200) | Focus/astigmatism changes as instrument state |
| Kusumi T. et al. New Poisson denoising method for pulse-count STEM imaging. *Ultramicroscopy* 264, 113996 | 2024 (issue 2024-10) | Peer reviewed | https://doi.org/10.1016/j.ultramic.2024.113996 | Yes (Crossref, DOI 200) | Poisson statistics of counted electron images |
| Hollenbach J. D. et al. Real-time tracking of structural evolution in 2D MXenes using theory-enhanced machine learning. *Sci. Rep.* 14, 17881 | 2024 (online 2024-08-02) | Peer reviewed | https://doi.org/10.1038/s41598-024-66902-4 | Yes (Crossref, DOI 200) | Temporal tracking of structural evolution with physics-informed ML |
| Rangel DaCosta L. et al. A robust synthetic data generation framework for machine learning in HRTEM. *npj Comput. Mater.* 10, 165 | 2024 (online 2024-07-29) | Peer reviewed | https://doi.org/10.1038/s41524-024-01336-0 | Yes (Crossref, DOI 200) | Simulated training data and generalisation |
| Leitherer A. et al. Automatic identification of crystal structures and interfaces via artificial-intelligence-based electron microscopy. *npj Comput. Mater.* 9, 179 | 2023 (online 2023-10-02) | Peer reviewed | https://doi.org/10.1038/s41524-023-01133-1 | Yes (Crossref, DOI 200) | EM image classification trained on simulations, with uncertainty |
| Xu P., Ji X., Li M., Lu W. Small data machine learning in materials science. *npj Comput. Mater.* 9, 42 | 2023 (online 2023-03-25) | Peer reviewed | https://doi.org/10.1038/s41524-023-01000-z | Yes (Crossref, DOI 200) | Small-data ML strategy |
| Li K., DeCost B., Choudhary K., Greenwood M., Hattrick-Simpers J. A critical examination of robustness and generalizability of ML prediction of materials properties. *npj Comput. Mater.* 9, 55 | 2023 (online 2023-04-07) | Peer reviewed | https://doi.org/10.1038/s41524-023-01012-9 | Yes (Crossref, DOI 200) | Distribution shift; random splits optimistic |
| Witman M. D., Schindler P. MatFold: systematic insights into materials discovery models' performance through standardized cross-validation protocols. *Digital Discovery* 4, 625–635 | 2025 | Peer reviewed | https://doi.org/10.1039/D4DD00250D | Yes (Crossref) | Group (leave-cluster-out) hold-out validation |
| Bates S., Hastie T., Tibshirani R. Cross-validation: what does it estimate and how well does it do it? *J. Am. Stat. Assoc.* 119(546), 1434–1445 | 2024 (online 2023-05-15; issue 2024) | Peer reviewed | https://doi.org/10.1080/01621459.2023.2197686 | Yes (Crossref) | Meaning of CV estimates; nested CV |
| Kapoor S., Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 100804 | 2023 | Peer reviewed | https://doi.org/10.1016/j.patter.2023.100804 | Yes (Crossref, DOI 200) | Leakage taxonomy |
| Kapoor S. et al. REFORMS: consensus-based recommendations for machine-learning-based science. *Sci. Adv.* 10(18), eadk3452 | 2024 (2024-05-03) | Peer reviewed | https://doi.org/10.1126/sciadv.adk3452 | Yes (Crossref) | Reporting standards |
| dos Reis R. TEM-view at the Machine Learning for Microscopy Hackathon 3 (challenge kit, simulated data, scorer), commit 8cc3755 | 2026 (commit 2026-12-14) | Dataset / software (not a paper) | https://github.com/Advanced-EM/TEM-view-hackathon-2026 | Yes (official repository, pinned submodule) | Data, rules and official scorer |
| scikit-learn developers. scikit-learn 1.7.1 | 2025 (PyPI release 2025-07-18) | Software release (not a paper) | https://scikit-learn.org/ | Yes (PyPI) | Implementation of models, Ledoit–Wolf shrinkage LDA, CV utilities |

## 5. Reference-to-claim mapping (used in the paper and summary)

| Claim in paper / summary | Supporting reference(s) |
|---|---|
| Beam damage in beam-sensitive frameworks is dominated by radiolysis and accumulates with dose; crystallinity is lost progressively | Liang2024; Zhan2024 |
| Information from beam-sensitive (incl. organic/biological) specimens is dose-limited | Egerton2024; EgertonNave2026 |
| Biomolecule damage progresses in stages with cumulative dose, high-resolution detail first | Xue2022; Shi2022 |
| "mof is always beam" (README) is physically plausible | Liang2024; Zhan2024 (the rule itself comes from the challenge README: TEMview2026) |
| Focus/astigmatism changes are instrument-state changes that can be estimated from images | Schubert2024 |
| Counted electron images are Poisson-distributed; residuals should be normalised by Poisson variance | Kusumi2024 |
| Beam-induced motion within multi-frame exposures requires frame-wise (global then local) alignment | Kong2026 |
| ML is increasingly used for automated (S)TEM interpretation; physics/domain knowledge improves it | Kalinin2022; Botifoll2022; Hollenbach2024 |
| Temporal tracking of structural evolution can be automated with physics-informed ML | Hollenbach2024 |
| Models trained on simulated EM data need uncertainty and may not transfer to experiment | Leitherer2023; RangelDaCosta2024 |
| With small data, informative features matter more than model capacity | Xu2023 |
| Random splits overestimate generalisation; group (specimen) hold-out is more honest | Li2023; Witman2025 |
| CV estimates the procedure's expected error; nested CV for honest uncertainty | Bates2024 |
| Leakage (incl. via selection/pre-processing) is a common failure in ML-based science | KapoorNarayanan2023 |
| Reporting follows consensus recommendations | Kapoor2024 |
| Shrinkage LDA (Ledoit–Wolf), stratified/group CV implementation | sklearn2025 |
| Data, scoring rule, specimen–class admissibility | TEMview2026 |

**Concepts stated without a citation because only pre-2022 sources were found** (per the exclusion policy,
these are explained in the text rather than attributed to an older paper or a substitute):
- the Wilson score interval for a binomial proportion;
- the Ledoit–Wolf shrinkage covariance estimator (cited only through its scikit-learn implementation);
- label-permutation tests for classifier significance;
- variance-stabilising transforms for Poisson data;
- sub-pixel cross-correlation registration.

**Removed from the earlier draft** (published before 2022, now excluded): Egerton 2004; Guizar-Sicairos 2008;
Varma & Simon 2006; Meyer 2012; Savitzky 2018; Zhang 2018; Rohou & Grigorieff 2015; Li 2013; Ledoit & Wolf 2004;
Ojala & Garriga 2010; Grant & Grigorieff 2015; Anscombe 1948; Wilson 1927; Cawley & Talbot 2010.

## 6. Final date audit

`python -m src.phase3b.verify_references` reports **22/22 verified, 0 outside 2022-01-01 to 2026-12-18**. The
research paper and the two-page summary cite only keys from this table. A text check for pre-2022 years in
their reference lists and citations is part of the document checks (see `docs/REPRODUCIBILITY_GUIDE.md`).

## 7. Limitations of this review

- Valency MCP was unavailable. General web search has no structured year filters, so recall for niche topics
  (detector-defect characterisation, low-SNR drift correction 2022–2026) may be incomplete. These gaps are
  stated rather than filled.
- Claims attributed to references are limited to what the abstracts and verified metadata support. Full texts
  behind paywalls were not read in full.
- No preprints were selected. Candidates seen only as preprints (e.g. arXiv 2302.14629, 2410.14873,
  2412.20358, 2511.03933) were not cited.
