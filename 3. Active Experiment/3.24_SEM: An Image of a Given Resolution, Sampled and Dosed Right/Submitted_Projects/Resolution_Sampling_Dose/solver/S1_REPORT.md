---
title: "Automated focus, stigmation, sampling and dose on a GeminiSEM digital twin"
subtitle: "ML in Microscopy Hackathon 3 (HU Berlin), challenge S1 `sem_resolution_dose`: solution report"
author: "Johan Westraadt"
date: "December 2026"
documentclass: extarticle
fontsize: 9pt
geometry: margin=1.25cm
colorlinks: true
header-includes:
  - \usepackage{booktabs}
  - \usepackage{mathtools}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \setlength{\parskip}{2.5pt}
  - \usepackage{titling}
  - \setlength{\droptitle}{-2.3cm}
---

# Summary

**The task.** Given a target resolution and high tension, acquire *one* image of a gold-on-carbon specimen whose probe (d50, including defocus and astigmatism) is no larger than the target, whose pixel lies between target/3 and target/2 (Nyquist), and whose gold/carbon contrast-to-noise ratio (CNR) is at least 5, in as little instrument time $t$ as possible. Score $1/(1+t/60\,\mathrm{s})$, zero if any check fails. The tool may use only SmartSEM `Get`/`Set`/`Execute`/`Grab` and the images, not the simulator's hidden state.

**The solution.** A physics-based, model-fitting controller, no trained network. Pairs of frames taken symmetrically about the focus are compared in Fourier space: the log ratio of their power spectra cancels the unknown specimen and gives defocus and astigmatism in one linear fit; the shift between the same two frames gives the aperture misalignment. Coarse-to-fine stages bring the column to focus in a few pairs; the final frame's magnification and scan rate are then set for Nyquist sampling and the dose. The same code runs unchanged on the SEM twin (option A) and the challenge harness (option B).

**Result.** 69 of 69 practice runs passed all four checks (resolution, sampling, dose, high tension) on 15 distinct seeds, including starts from a deliberately scrambled column. Mean score 0.974 on the twin (30 runs) and 0.962 on the harness (39 runs); each run takes 1.1-3.0 s of instrument time.

| Task | Target | Backend | Probe d50 (nm) | Pixel (nm) | CNR (need 5) | Time (s) | Score |
|:---|:---|:---|:---|:---|:---|:---|:---|
| S1-a, 15 kV, 1024 x 768 | 2 nm | twin | 0.79-0.86 | 0.90 | 7.8-9.7 | 1.1-1.6 | 0.974-0.982 |
| | | harness | 0.63-0.64 | 0.90 | 8.5-10.0 | 2.2-2.8 | 0.956-0.964 |
| S1-b, 5 kV, 1024 x 768 | 4 nm | twin | 0.98-1.15 | 1.80 | 10.8-11.9 | 1.1-1.6 | 0.974-0.982 |
| | | harness | 0.88-1.27 | 1.80 | 8.2-8.6 | 2.0-2.6 | 0.959-0.967 |
| S1-c, 15 kV, 2048 x 1536 | 10 nm | twin | 0.80-1.21 | 4.50 | 11.0-11.1 | 2.1-3.0 | 0.952-0.966 |
| | | harness | 0.63-0.91 | 4.50 | 9.0-9.1 | 2.3-2.9 | 0.955-0.963 |

The pixel is always 0.45 x target (allowed band 0.33-0.50), so 2.2 pixels per target resolution with a 10 % margin. Time costs 2-5 % of the maximum score.

![S1-a on the SEM twin, central 384 x 384 pixels at 0.9 nm per pixel. Left: the starting column state, with the streaks of an astigmatic probe (d50 5.1 nm, fails). Right: the solver's final frame (d50 0.8 nm, CNR 8.7, passes).](report/figs/S1-a_seed3_twin_before_after.png){width=35%}

# Method

**Where it comes from.** Estimating focus and both astigmatism terms from two images at different focus settings is the idea of MAPFoSt [1]; automatic SEM focusing and stigmation goes back to at least [2]. MAPFoSt is a Bayesian estimator; this solver uses its own, simpler linear fit to the log ratio of the power spectra and no MAPFoSt code. The GeminiSEM twin's own built-in autofocus also uses MAPFoSt. Image shifts are measured by phase correlation [3], and gold and carbon are separated with Otsu's threshold [4].

1. **Defined state.** Read every control back and set only what differs, since each `Set` costs time (on the harness the aperture alone costs 1 s): InLens, 20 µm aperture, high-current mode, 512 x 384 store. A control without read-back is treated as absent and its correction skipped.
2. **Focus pairs, coarse to fine:** (10 nm pixels, $\pm d$ = 5 µm), (3 nm, 1.5 µm), (1 nm, 0.3 µm). The finest stage repeats until the residuals are below threshold. The response gains are calibrated inside the run from the first two pairs.
3. **Stigmator centring** from one pair with the stigmators at $\pm 3$ %.
4. **Final frame** at the task's store, pixel 0.45 x target, at the scan rate chosen for the dose (below).

**Defocus and astigmatism from a power-spectrum ratio.** With defocus $f$ and astigmatism $\mathbf A = (p,q)$, a Gaussian probe has covariance $\boldsymbol\Sigma(f) = s_0^2\mathbf I + (\alpha/2)^2[(f^2+|\mathbf A|^2)\mathbf I + 2f\mathbf M_A]$, $\mathbf M_A = \begin{psmallmatrix} p & q\\ q & -p\end{psmallmatrix}$, and an image's power spectrum is $P(\mathbf k) = |\hat O(\mathbf k)|^2 e^{-4\pi^2\mathbf k^{\mathsf T}\boldsymbol\Sigma\mathbf k} + N$. In the log ratio of the noise-subtracted spectra of frames at $f\pm d$ the specimen $|\hat O|^2$, the in-focus size $s_0$ and $|\mathbf A|^2$ all cancel, leaving a model linear in four numbers:
$$\ln\frac{P_+-N_+}{P_--N_-} = c_0 - 4\pi^2\big[D(k_x^2+k_y^2) + P(k_x^2-k_y^2) + Q\,2k_xk_y\big],\qquad f = D/\kappa,\ \ \mathbf A = (P,Q)/\kappa,\ \ \kappa = (\alpha/2)^2 4d/\mathrm{px}^2.$$
The isotropic term gives the defocus *with its sign*, the anisotropic terms the stigmator correction. It is a weighted least-squares fit over the frequencies where both spectra exceed 3 x the noise; the reduced $\chi^2$ flags pairs that do not follow the model.

**Alignment from image shifts.** A misaligned aperture moves the image when the focus changes; the phase correlation of the same pair gives the shift $\boldsymbol\Delta$ and $\mathbf m = \mathbf J_{\mathrm{ap}}^{-1}\boldsymbol\Delta/2d$. A stigmator pair at $\pm\delta$ gives the centring error $\mathbf c = \mathbf G_{\mathrm{sa}}^{-1}\boldsymbol\Delta/2\delta$; without it the stigmator correction itself moved the final frame by up to 200 nm and the scored CNR collapsed.

**Sampling and dose.** The pixel is always 0.45 x target, set through the magnification at the task's store size. The dose is set by the scan rate. The solver estimates the CNR from the last focus pair (contrast from the gold and carbon pixels, noise from the difference of the two frames) and scales it with $\sqrt{\text{dwell}}$. It uses a safe scan rate for each task, or one rate faster when the predicted CNR is at least 7.

![One focus pair on the misaligned twin (S1-a). 1a, 1b: the two frames. 2a, 2b: their power spectra. 3: their log ratio, in which the specimen cancels. 4: the fitted model. 5: the residual. 6: the phase correlation, whose peak is the shift that gives the aperture alignment.](report/figs/walk_S1-a_seed3_1.png){width=56%}

# Limitations

- **Calibration.** The response matrices $\mathbf J_{\mathrm{stig}}, \mathbf J_{\mathrm{ap}}, \mathbf G_{\mathrm{sa}}$ and the starting convergence angles were measured once on the twin (with access to its truth); only the gains are re-measured in each run. Another column or high tension needs them re-measured.
- **Model.** The probe is assumed Gaussian with only defocus and two-fold astigmatism. That is exact on the twin and approximate on the harness, whose wave-optical probe makes the gain depend on defocus (one or two small overshoots before convergence). Coma, three-fold astigmatism and chromatic blur are not modelled.
- **Fixed safe scan rates** per task; a dimmer specimen or noisier detector would erode the CNR margin (minimum 7.8 seen). The secret seeds are untested; 15 practice seeds passed.

# Transfer to a real microscope

The approach is instrument-agnostic in principle: it needs only image pairs and the standard focus, stigmator and alignment controls, and it measures defocus with its sign from one pair instead of a through-focus sweep. Moving it to a real GeminiSEM would need: (1) an automatic **calibration routine** for the response matrices on a test specimen, rerun per high tension and aperture; (2) **drift handling**, since drift between the two frames is indistinguishable from aperture misalignment (alternate the order of the pair, or average $f+d, f-d, f+d$); (3) **lens hysteresis** and settling times, which make each `Set` slower and less repeatable than in the simulators (normalise lenses, step from one side); (4) a **detector model** for the dose: real brightness/contrast and amplifier gain mean grey levels are not electron counts, so the noise-to-dose scale has to be calibrated from the variance-versus-mean of the images; (5) specimen effects absent here: **carbon contamination and beam damage** from repeated high-magnification pairs, charging, and specimens with less texture than gold-on-carbon, where the spectral fit has fewer usable frequencies. The $\chi^2$ test and the coarse-to-fine design already give a natural fallback: a pair that does not fit is repeated at a coarser stage or on another field.

# Acknowledgements

The literature research, the solver's design and implementation, the testing and this report were carried out with Claude Code (Anthropic), an AI coding agent, under the author's direction. Thanks to the hackathon organisers and the Berlin group for the digital twin and for making the code freely available.

# References

1. Binding, J., Mikula, S. & Denk, W. (2013). Low-dosage maximum-a-posteriori focusing and stigmation. *Microscopy and Microanalysis* 19(1), 38-55. [doi:10.1017/S1431927612013852](https://doi.org/10.1017/S1431927612013852)
2. Erasmus, S. J. & Smith, K. C. A. (1982). An automatic focusing and astigmatism correction system for the SEM and CTEM. *Journal of Microscopy* 127(2), 185-199. [doi:10.1111/j.1365-2818.1982.tb00412.x](https://doi.org/10.1111/j.1365-2818.1982.tb00412.x)
3. Kuglin, C. D. & Hines, D. C. (1975). The phase correlation image alignment method. *Proc. IEEE Int. Conf. on Cybernetics and Society*, 163-165.
4. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. Systems, Man, and Cybernetics* 9(1), 62-66. [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
