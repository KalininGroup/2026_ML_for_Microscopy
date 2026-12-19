# Prior work: code and literature for the AFM image-quality score (challenge 1.12)

Updated: 2026-12-15. Prior-work scout agent (PC 1, about 13:08-13:20, short web search). [V] = agent read the page, [U] = snippet only; not re-checked by us. Licences must be re-read before reuse in the public repo. Overview: [prior work](prior-work.md).

Date 2026-12-15, about 15 min of search. Builds on knowledge_base/concepts/quality-score-noise-research.md (does not repeat it).
Tags: [V] I read the page, README or PDF text; [U] search snippet only. Effort = hours to get it working in our code.

## Environment check (microhack env, `F:\Anaconda\envs\microhack\python.exe`, checked with find_spec)
- scipy: YES. gwyfile: YES. scikit-image: NO (the brief assumed it was installed). PyWavelets: NO. torch: NO. frc: NO.
- So `skimage.restoration.estimate_sigma` needs `scikit-image` (it pulls in PyWavelets) added to environment.yml first.
  Alternatively, reimplement it in about 10 lines of numpy (MAD of the finest diagonal Haar detail / 0.6745).

## Code and tools (best reuse first)

| # | Item | URL | Licence | Verdict | Effort | Tag |
|---|------|-----|---------|---------|--------|-----|
| 1 | spmsimu + reward function of Liu, Kalinin et al. 2024 (trace/retrace reward, BoTorch BO) | https://github.com/RichardLiuCoding/spmsimu ; https://github.com/RichardLiuCoding/aespm | MIT | ADAPT (reward formula; skip their simulator, we have ours) | 2-3 | [V] paper, [V] README |
| 2 | scipy.signal (welch, csd, coherence), scipy.fft, scipy.ndimage | installed | BSD | USE AS-IS: building blocks for PSD, line-pair FRC, HHCF | 0 | known |
| 3 | `frc` package (TU Delft, ten Brink; FRC lib behind Rieger 2024) | https://github.com/tmtenbrink/frc | MIT / Apache-2.0 | ADAPT: use `two_frc` + `frc_res` (1/7 or half-bit) on even/odd-line or trace/retrace pairs; NOT `one_frc` | 1-2 | [V] README |
| 4 | skimage.restoration.estimate_sigma (Donoho-Johnstone MAD of wavelet details) | https://scikit-image.org/docs/stable/api/skimage.restoration.html | BSD | USE AS-IS as a baseline noise sigma; needs scikit-image installed | 0.5 | [V] docs |
| 5 | skimage.restoration.calibrate_denoiser (J-invariance / Noise2Self) | same page | BSD | IDEA ONLY: self-supervised loss minimum approximates noise variance; mask whole lines (fast-axis noise is correlated) | 2 | [V] docs |
| 6 | Gwyddion statistical functions (ACF, HHCF, PSDF 1D/radial, Gaussian/exponential fits with sigma, T; bias-corrected ACF) | https://gwyddion.net/documentation/user-guide-en/statistical-analysis.html | GPL-2+ | IDEA ONLY / reference: reimplement in numpy, use the GUI to cross-check our values on the Nanosurf file | 2 | [V] |
| 7 | pygwy | https://gwyddion.net/documentation/user-guide-en/pygwy.html | GPL | SKIP: Python 2.7 only; Gwyddion 3 GObject-introspection is work in progress | - | [U] |
| 8 | gwyfile (already in env) | https://pypi.org/project/gwyfile | MIT [U] | USE AS-IS if data comes as .gwy | 0 | [U] |
| 9 | Pruchnik ICC code | https://pmc.ncbi.nlm.nih.gov/articles/PMC10874965/ | none published | ADAPT from paper: MATLAB R2021a, bior4.4 filter bank, Morlet/Fan CWT; no code statement, only "data on request". Reimplement with scipy (Welch PSD first, CWT later via PyWavelets) | 3-4 | [V] |
| 10 | TopoStats (flattening, `topostats.scars.remove_scars`) | https://github.com/AFM-SPM/TopoStats | GPL-3 / LGPL-3 | IDEA ONLY: scar detector (1-4 px wide streaks) as a "scar fraction" quality term; heavy dependency, reimplement | 1-2 | [U] docs |
| 11 | ColabBTR (Matsunaga 2023, differentiable blind tip reconstruction, PyTorch) | https://github.com/matsunagalab/colabbtr | MIT [U] | IDEA ONLY for the tip-degradation part: track estimated tip width over frames. Needs torch. Simpler: Villarrubia erosion with scipy.ndimage grey_erosion | 3-5 | [U] |
| 12 | surfalize (ISO 25178 Sa, Sq, Sal, Str...) | https://github.com/fredericjs/surfalize | GPL-3.0 | SKIP for the score (no PSD/HHCF, no .nid reader, self-declared unvalidated filters); Sa/Sq/Sal are trivial in numpy | - | [V] README |
| 13 | SurfaceTopography (PSD, ACF, rms height, many readers) | https://pypi.org/project/SurfaceTopography/ | MIT [U] | IDEA ONLY: reference for PSD conventions; heavy, possibly needs compiled parts | - | [U] |
| 14 | siFRC (single-image FRC, CLI) | https://github.com/prabhatkc/siFRC | no licence file | SKIP: no licence, CLI only, split method undocumented | - | [V] README |
| 15 | miplib (Koho 2019 one-image FRC, FRC-based filtering) | https://github.com/sakoho81/miplib | BSD [U] | IDEA ONLY: its one-image split is pixel-based and assumes white noise; invalid on the AFM fast axis | - | [U] |
| 16 | pyiqa (IQA-PyTorch: NIQE, BRISQUE, MUSIQ...) | https://github.com/chaofengc/IQA-PyTorch | CC BY-NC-SA 4.0 + NTU S-Lab (non-commercial) | SKIP: non-commercial licence, torch, natural-image statistics | - | [U] |
| 17 | piq (PyTorch Image Quality) | https://github.com/photosynthesis-team/piq | not checked | SKIP: same objection (natural-image priors, 8-bit), torch | - | [U] |
| 18 | Nanosurf Studio "Automated Setup" | https://www.nanosurf.com/en/video/automated-setup-in-nanosurf-studio | proprietary | IDEA ONLY: covers optics, crosstalk, thermal-tune calibration, approach; NO image-quality or noise optimiser found | - | [U] |
| 19 | Competitors: Bruker ScanAsyst (continuous image-quality monitoring, auto-gain), NT-MDT ScanT | https://www.bruker.com/en/products-and-solutions/microscopies/materials-afm/scanasyst-plus.html ; https://ntmdt-si.com/resources/applications/an104 | proprietary | IDEA ONLY: pitch framing ("what ScanAsyst does, but open and scored") | - | [U] |

Nanosurf support page (https://www.nanosurf.com/en/support/how-does-afm-work) [U]: the I gain dominates image quality, P adds a little, D only for tall edges.
Operator rule (Bruker/KTH guides) [U]: raise the gain until noise appears, then back off. That gives a natural reward: noise metric vs. tracking-error metric.
No Nanosurf app note on noise or an image-quality score was found (two searches).

## Standards
- ISO 11952:2019 (SPM geometric quantities, scan-axis calibration). Annex on "superposition of disturbing influences in the topography image" and a drift clause. No quality score. [U]
- ISO 11039:2012 (SPM drift rate), ISO 13095:2014 (AFM probe shank shape in situ). No noise standard found. [U]
- A VDI/VDE guideline on SPM geometric measurement has a section "Rauschen des Geraets" (number unconfirmed). [U]
- ISO 25178 (areal roughness Sa, Sq, Sal...): describes the surface, not image quality. Use Sq only as the signal term. [D]
- Vendor practice: noise floor = RMS of a zero-size scan (e.g. Bruker FastScan below 40 pm). Boise State SOP: https://www.boisestate.edu/wp-content/uploads/sites/551/2022/10/Noise-Floor-Measurement-Dimensional-Calibration-SOP-1_3-1.pdf [U]

## Literature
1. Liu, Proksch, Bemis, ..., Kalinin, "Machine learning-based reward-driven tuning of SPM: towards fully automated microscopy", arXiv 2408.04055 (2024). https://arxiv.org/abs/2408.04055 [V, PDF text]
   - The reward is computed from trace/retrace LINE pairs, about 100x faster than whole images.
   - Reward = -log of the sum of four terms:
     - height alignment: |trace - retrace| after line levelling and a lag shift-match;
     - phase term: fraction of pixels below the free-air phase (repulsive mode);
     - distance term: probe height vs. the global lowest position;
     - contrast term: std of the height lines.
   - Log arguments are clipped at e. GP + EI via BoTorch, with a human-prior acquisition mask.
   - It notes that pure trace/retrace PI tuning "leads to rapid probe and sample degradation".
   - This is the closest prior art to 1.12. Our score should add a noise/information term (ICC/FRC) and say what is new.
2. Liu, Kalinin, "The power of the Pareto front: balancing uncertain rewards...", arXiv 2504.06525 (2025). https://arxiv.org/abs/2504.06525
   - Multi-objective BO for SPM (quality vs. reproducibility vs. efficiency). Metric details not on the abstract page. [U]
3. Mandal et al., "Autonomous microscopy experiments through LLM agents", arXiv 2501.10385 (2024/25).
   - An AFM PID tuning task; the snippet says the objective minimises the trace-retrace difference. Not confirmed on the abstract page. [U]
4. arXiv 2310.17765 (2023): autonomous STM convergence with a GP surrogate. Image quality is scored from FFT peak intensity. Relevant only for lattice samples. [U]
5. Gelman, ..., Fantner, Azuri, "Deep learning for enhancement of low-resolution and noisy SPM images", Beilstein JNano 16, 1129 (2025). https://www.beilstein-journals.org/bjnano/articles/16/83 [V]
   - Applied NIQE, Ma, PI and Fourier sharpness to min-max normalised 8-bit AFM height maps.
   - NIQE separated methods on one dataset but not the other. The authors say absolute values are "not optimal" for AFM.
   - This is the evidence for SKIP on BRISQUE/NIQE as the primary score; at most a secondary comparison.
6. Pruchnik, Putek, Gotszalk, Sci. Rep. 14 (2024), wavelet ICC. [V] Code availability: none stated; MATLAB R2021a; bior4.4. (Metric itself already in the KB.)
7. Rieger, Droste, Gerritsma, ten Brink, Stallinga, "Single image Fourier ring correlation", Opt. Express 32(12) 21767 (2024). https://doi.org/10.1364/OE.524683
   - Binomial split of Poisson photon counts. Data: 4TU 10.4121/3f285c07-93c0-4a8a-bbcd-bc60ed749c88. [U]
   - NOT applicable to AFM heights: there are no counts, and `one_frc` refuses non-integer or negative input [V README].
   - Use their `two_frc` with physical splits instead.
8. Koho et al., "Fourier ring correlation simplifies image restoration in fluorescence microscopy", Nat. Commun. 10, 3103 (2019). https://pmc.ncbi.nlm.nih.gov/articles/PMC6629685
   - One-image FRC and FRC-based filtering, implemented in miplib. [U]
9. Matsunaga et al., "End-to-end differentiable blind tip reconstruction for noisy AFM images", Sci. Rep. 13, 129 (2023). https://doi.org/10.1038/s41598-022-27057-2
   - It notes the tip changes during measurement. Dongmo et al. tracked tip volume vs. a noise threshold. [U]
   - Route to the "tip degradation criterion" via an estimated tip radius per frame.
10. Villarrubia, "Algorithms for scanning probe microscopy image simulation, surface reconstruction and tip estimation", J. Res. NIST 102 (1997).
    - Blind tip estimation with C code in the appendix; noise threshold needed. https://math.nist.gov/pub/spm_morph/paper.pdf [U]
11. Zhang, Ren, Hu, "AFM_YOLO-ResNet", IEEE Access (2024).
    - Supervised artifact/defect classifier that names tip degradation. Needs labels, so SKIP for us. https://doaj.org/article/be776a1212044a21802b7ac1ddd5c55b [U]
12. arXiv 2602.04051 (2026): AFM artifact classify-segment-inpaint pipeline. A classifier stage flags artifact images. [U]
13. No AFM-specific FRC paper found (third search, trace/retrace + FRC). This confirms the KB note; the novelty claim stays open.

## What this means for the build [D]
- Minimal stack, nothing new to install:
  - scipy Welch PSD along the fast axis -> white-noise plateau N -> ICC-like log2(S/N) integral;
  - even/odd-line or trace/retrace FRC via numpy FFT rings, or the `frc` package `two_frc`;
  - HHCF/ACF nugget in numpy;
  - MAD noise sigma (numpy reimplementation of estimate_sigma).
- Add the Liu 2024 trace/retrace alignment term as the "tracking" component. Cite it, then differentiate:
  - they score tracking, while we score information/SNR;
  - we validate against injected noise with known sigma (our simulator).
- Tip degradation: report the trend in FRC cutoff / ICC bandwidth across frames, plus an optional blind-tip-radius estimate. Do not use a supervised classifier.
