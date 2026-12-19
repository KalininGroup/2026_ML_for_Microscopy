# Prior work: online tip-state / tip-change detection and causal change-point code (3.10)

Updated: 2026-12-15. Prior-work scout agent (PC 1, about 13:08-13:20, short web search). [V] = agent read the page, [U] = snippet only; not re-checked by us. Licences must be re-read before reuse in the public repo. Overview: [prior work](prior-work.md).

Scout date 2026-12-15, ~30 min budget. [V] = page/README/paper methods read; [U] = search snippet only.
Not repeated: knowledge_base/concepts/open-spm-data-and-btr-code.md.

## Bottom line
- No public code does online, line-by-line AFM tip-change detection with damage classes. Closest is
  Gordon et al. 2020 (rolling window of 20 STM lines + LSTM), no code released. Everything else is per image.
- So the detector is ours to build. Best reuse is the change-point layer: a 30-line numpy/numba
  CUSUM (or Page-Hinkley) on per-line features, plus optionally BOCPD for a calibrated p(change).
  Both are causal, O(1) or O(R) per line, deterministic. ruptures is offline only (useful for
  labeling/val analysis, not the online path).
- Literature gives us: (1) the window size floor (about 20 lines) at which learned line-window
  classifiers match full-image accuracy; (2) "N consecutive bad" debounce (DeepSPM) as a crude
  CUSUM; (3) template matching / cross-correlation vs a reference patch as a strong ML-free
  baseline (Barker 2024), which maps to our per-line feature idea (correlate current line window
  with the pre-change window).

## (a) Tip-state / tip-change detection in SPM

| Item | What | URL | Licence | Verdict | h | |
|---|---|---|---|---|---|---|
| DeepSPM (Krull et al. 2020) | Autonomous LT-STM: CNN classifies each full image good/bad probe (7589 labelled MgPc/Ag(100) images, ~94% acc); lost contact/crash detected by apparent-height distribution (flat image); RL agent picks 1 of 12 conditioning actions; triggers repair only after 10 consecutive bad images | github.com/abred/DeepSPM ; doi 10.1038/s42005-020-0317-3 | repo has LICENSE.txt, type not shown on page [U]; paper CC-BY | IDEA ONLY (per image, TF1, LabVIEW/Nanonis, STM data) | 0 | [V] README + paper pp.3-5 |
| Rashidi & Wolkow 2018 | STM H:Si(100): CNN on 28x28 crops of isolated dangling bonds, sharp vs double tip; majority vote over bonds, >99% op. accuracy; ~3500 labelled crops | arxiv.org/abs/1803.07059 ; patent US11320455 | paper arXiv; method patented (Quantum Silicon) | IDEA ONLY: "vote over many local features" for double-tip class | 0 | [V] methods |
| Gordon et al. 2019 (multi-class ensembles) | Full-image CNN ensemble, majority vote; H:Si + Au(111)/Cu(111), 5 bad classes + sharp; separate binary "tip change" net; human labellers agree only 73% | arxiv.org/abs/1903.09101 | arXiv | IDEA ONLY | 0 | [U] |
| Gordon, Junqueira, Moriarty 2020, MLST 1 015001 | Real-time tip state from rolling window of W=20 scanlines (also 30/40), lines flattened + z-scored, VGG-like CNN per window then LSTM(256) over windows (LRCN). AUROC 0.960 vs 0.963 full image; single line 1D-CNN AUROC 0.853; padding hurts. No code/data released | arxiv.org/abs/1907.13401 | arXiv / journal OA | ADAPT the design (window+temporal model) if we add a learned leg; no code | 0 code / 6-10 to reimplement small 1D version | [V] methods |
| Barker, Blowey, Brown, Sweetman 2024, ACS Nano 18, 2384 | Tip-state classification without ML: template matching / cross-correlation vs one reference image of the expected motif (or circularity), rotation-tolerant; accuracy comparable to CNN on Si(111)/B:Si(111); fails on featureless surfaces | doi 10.1021/acsnano.3c10597 ; eprints.whiterose.ac.uk/id/eprint/208756 | CC-BY 4.0 | IDEA ONLY: self-reference correlation (pre-onset window as template) as a per-line feature; note flat-surface failure = our "unknowable" stripes | 2-3 (feature) | [V] abstract + intro, methods [U] |
| KalininGroup/ofdspm | "Outlier/Failure Detector for SPM at image level": AFM 256x256 height/amp/phase/Z trace+retrace; RandomForest on stat features, Barlow-Twins ResNet, ResNet18+LR; 5 ordinal wear classes (pristine..broken); real-time listed as "upcoming"; no dataset linked | github.com/KalininGroup/ofdspm | none shown | IDEA ONLY: its hand-built stat feature list and ordinal wear scale; not online | 1 to mine features | [V] README |
| NIST Killgore resonance-based wear tracking | Tracks tip size during use via contact-resonance frequency shift (not imaging) | nist.gov/node/400606 | public | SKIP (needs cantilever dynamics we do not get) | 0 | [U] |
| CD-AFM tip qualification (NIST, PMC7724968, PMC4803071) | Industry practice: periodic tip-width calibration on characterizer / single-crystal Si (110) ridges, wear rate per sidewall travel; not in-line during measurement scans | pmc.ncbi.nlm.nih.gov/articles/PMC7724968 | public domain/OA | IDEA ONLY: story line "we replace periodic offline qualification by online detection"; erosion-based shape check = Villarrubia | 0 | [U] |
| Wang et al. 2021 J Phys Chem A (Berkeley) | STM tip conditioning via ML on dI/dV spectra (Au(111) surface state) | kavli.berkeley.edu/node/936 | - | SKIP (spectroscopy) | 0 | [U] |
| Zhang et al. 2026 arXiv 2602.04051 | AFM artifact classifier + segmentation + directional inpainting, per image, no code | arxiv.org/abs/2602.04051 | arXiv licence | SKIP for detection | 0 | [V] abstract |
| AFM_YOLO-ResNet 2024 | Detect/classify artifacts in finished AFM images | par.nsf.gov/servlets/purl/10556113 | - | SKIP | 0 | [U] |
| Mic-hackathon 2024 (arXiv 2506.08423) | Includes a tip-artifact removal project predicting tip PSF under severe degradation; code in KalininGroup/Mic-hackathon-2024-codes-publication | arxiv.org/abs/2506.08423 | repo licence not checked | IDEA ONLY (removal, not detection); check repo if a tip-PSF net is wanted | 0-1 | [U] |

## (b) Change-point code for causal per-line use

Per line we emit a few features (radius ladder, sharp-top residual, ghost autocorrelation, trace-retrace
residual). Need: causal, deterministic, << 1 ms per line. All candidates below are deterministic given input.

| Item | Causal/online? | Cost per line | URL | Licence | Verdict | h | |
|---|---|---|---|---|---|---|---|
| Own numpy/numba two-sided CUSUM (Page 1954) on z-scored features, mean/sd from lines 0..102 (pre-onset guaranteed) | yes | O(d) | - | ours | USE (write it): 30 lines, bit-identical, trivially auditable; tau from many generated clean scans | 1-2 | - |
| river.drift.PageHinkley (min_instances=30, delta, threshold=lambda, alpha forgetting, mode up/down/both; update(x), drift_detected) | yes, univariate | O(1) | riverml.xyz/latest/api/drift/PageHinkley | BSD-3 (river repo) [U] | IDEA ONLY / reference impl: adds a big dependency for 20 lines; copy the recursion | 0.5 | [V] |
| river ADWIN / KSWIN | online | ADWIN O(log W), KSWIN O(W) | riverml.xyz | BSD-3 [U] | SKIP (mean-shift on univariate stream; CUSUM is simpler, tunable latency) | - | [V] list only |
| bayesian_changepoint_detection (hildensia) v1.2.2 | yes: OnlineChangepointDetector(hazard, likelihood, max_run_length).update(x); StudentT / MultivariateT likelihoods; changepoint_probability(lag) | O(R) with run-length cap | github.com/hildensia/bayesian_changepoint_detection | MIT | ADAPT: now PyTorch-only dependency (env has no torch yet); good for a calibrated p_deg per line. Port the 40-line recursion to numpy/numba instead (Adams & MacKay 2007) | 2-3 | [V] README |
| bocd (y-bar), JackKelly/bayesianchangepoint | Adams-MacKay ports | O(R) | github.com/y-bar/bocd | MIT | IDEA ONLY: reference for a numpy port | - | [U] |
| changefinder (Yamanishi SDAR) | yes, update(x)->(score, predict), fixed state, smoothing lag of a few steps | O(order^2) | github.com/shunsukeaihara/changefinder | MIT | SKIP: needs statsmodels, AR-forecast residual model fits time series not our features; extra lag | - | [V] README |
| ruptures (Pelt, Binseg, BottomUp, Window, KernelCPD; costs L1/L2/Normal/RBF/AR...) | offline only | - | github.com/deepcharles/ruptures | BSD-2 | USE for offline: label/verify onset on val, choose features, `finalize()` segmentation (non-causal allowed there); not in online path | 1 | [V] |

## Literature (key + recent)
- Krull A, Hirsch P, Rother C, Schiffrin A, Krull C. Artificial-intelligence-driven SPM. Commun Phys 3, 54 (2020). doi 10.1038/s42005-020-0317-3. Image-level probe classifier + RL repair; flat-height-distribution test for crash/lost contact; debounce over 10 bad images. Use: crash rule and debounce idea. [V]
- Rashidi M, Wolkow RA. Autonomous SPM in-situ tip conditioning through ML. ACS Nano 12, 5185 (2018). arxiv 1803.07059. Sharp vs double tip from local motifs, vote. Use: double-tip evidence = consistency over many local features. [V]
- Gordon OM, Hodgkinson JEA, Farley SM, Hunsicker EL, Moriarty PJ. SPM state recognition with multi-class NN ensembles. arXiv 1903.09101 (2019/2020). Label noise 73% inter-rater; motivates synthetic exact-y0 labels. [U]
- Gordon OM, Junqueira FLQ, Moriarty PJ. Embedding human heuristics in ML-enabled probe microscopy. Mach Learn Sci Technol 1, 015001 (2020). arxiv 1907.13401. Only real line-window method: W=20 lines suffices; LSTM over windows beats cumulative averaging by 37% balanced acc. Use: window size, and "temporal model on window scores" instead of averaging. [V]
- Barker DS, Blowey PJ, Brown T, Sweetman A. Automated SPM tip state classification without ML. ACS Nano 18, 2384 (2024). Template matching matches CNN accuracy with one reference image. Use: correlation-vs-reference feature; cite for ML-free baseline. [V abstract/intro]
- Adams RP, MacKay DJC. Bayesian online changepoint detection. arXiv 0710.3742 (2007). Run-length recursion, truncation of low-mass run lengths. Use: p(change) per line, hazard = 1/(expected onset span ~800 lines). [U, well known]
- Page ES. Continuous inspection schemes. Biometrika 41 (1954); Lorden (1971) optimality of CUSUM for detection delay vs false-alarm rate. Use: justifies CUSUM for "low latency at fixed FAR" which is exactly the 3.10 scoring trade-off. [U, standard]
- Dixson RG et al. / NIST CD-AFM tip wear and tip-width calibration (PMC7724968, PMC4803071). Industry tip qualification is periodic and offline. Use: motivation slide. [U]
- SimuScan, Nat Commun 2026 (eprints.whiterose 239265, s41467-026-70421-3): synthetic AFM data with tip convolution, debris, noise. Already a domain in our data (20 % of surfaces per critique). [U]
- Zhang J et al. Artifact removal and restoration in AFM, arXiv 2602.04051 (2026): per-image classifier + segmentation; no tip-change timing. [V abstract]
- Gap: no 2022-2026 paper found on causal, per-line AFM tip-change detection with latency/FAR reporting. A detection-delay vs FAR curve per damage class would be novel for the submission. [search-based, not exhaustive]

## Suggested reuse plan (hours)
1. numba CUSUM over z-scored per-line features, reference stats from lines 0..102, lines < 103 forced p=0: 2 h.
2. Optional numpy BOCPD port (StudentT, run-length cap 512) giving calibrated p_deg_max: 3 h.
3. ruptures offline on val to check feature step sizes and pick CUSUM drift k: 1 h.
4. If a learned leg is added: small 1D-CNN on 20-line windows + GRU/LSTM over window scores (Gordon 2020 design), CPU deterministic: 6-10 h.
