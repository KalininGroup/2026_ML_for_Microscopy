---
title: "Fit the microscope, then the physics: calibration-profiled matching of MATBG cascades"
subtitle: "Challenge 2.3 Cascade Hunters · Machine Learning for Microscopy Hackathon 3 · December 2026"
geometry: "top=1.0cm,bottom=0.9cm,left=1.05cm,right=1.05cm"
fontsize: 9pt
documentclass: extarticle
header-includes: |
  \usepackage{titlesec}\titlespacing*{\subsection}{0pt}{4pt}{2pt}\titlespacing*{\section}{0pt}{5pt}{2pt}\setlength{\parskip}{1pt}\usepackage{enumitem}\setlist{nosep}\usepackage{titling}\setlength{\droptitle}{-3.2em}\pretitle{\begin{center}\large}\posttitle{\par\end{center}}\predate{}\postdate{}\date{}\usepackage{graphicx}
---

## Answer in one paragraph
The baseline compares each item with the 86 theory maps on axes it assumes are exact, but hard items move the gate and bias axes. We fit the axes separately for each theory map, and only then compare maps. On the 60 official dev items and on 600 further items from the organisers' public generator (our own seed, not tuned on), every answer is exact (baseline: 0.833 on dev). Both are closed-world: same generator, same 86-map grid; the 240 test answers stay with the organisers. On real data the method gives a different result: no theory map fits the samples as well as it fits any planted item. One mismatch needs no axis calibration: with the same model parameters, the fast IPT solver puts the two branches at neutrality 1.8 times further apart than the CT-QMC solver does. The real samples match the IPT value, and none of the five QMC sets reaches it.

## Method (Task 2)
![A planted hard item (left). With the axes assumed exact, the best map is wrong (middle); with the axes fitted, it is correct (right).](figures/fig1_calibration.png){width=49%}

The problem has the structure of a gravitational-wave template-bank search and of galaxy redshift fitting: discrete physical templates, each seen through continuous nuisance parameters. The rule from those fields: maximise over the nuisance parameters per template, then compare templates. The nearest earlier work on moiré microscopy learns model parameters from STM images with a neural network (Sobral et al. 2023; Tanksale and Stauber 2026); here the calibration is fitted per template instead.

* **Nuisance parameters, 7 per template, by search:** gate offset, gate scale, quadratic gate term, bias offset, bias tilt with filling, energy broadening, filling broadening. Maps are pre-broadened on the GPU; a Sobol start (384 points × 86 maps) feeds differential evolution on the best 24.
* **Linear parameters, closed form (variable projection, as in pPXF):** column gain, second-order tip background, c-electron weight.
* **Score:** robust per-column likelihood 0.5 log(q + 0.03). Decision: the map with the largest near-hit probability (temperature 0.01, fixed before dev); σ from the same weights.
* **Not used:** the list of gate columns present in a file. It is a function of the hidden calibration, so it is a leak; we report it here. The matcher never reads `twist_angle_deg`. We read the authors' angles in the dataset READMEs before this work; no fit, threshold or decision used them.

## Evidence
Planted items were made with the public generator and our own seed. Dev answers were opened one time only, after `matcher.py` was frozen (sha256 `6c7003fb84ad`). The official score is the weighted near-hit rate (|Δθ| ≤ 0.02°, |Δε| ≤ 1, same w0/w1); the exact rate beside it is stricter.

| Set (easy / medium / hard) | n | Baseline (near) | This work (exact) | This work (near) |
|---|---|---|---|---|
| Planted, seed 1 | 1000 each | 0.99 / 0.90 / 0.76 | — | — |
| Dev (official answers) | 60 | 0.833 overall | 60 / 60 | 1.000 |
| Held-out planted, not tuned on | 200 each | — | 600 / 600 | 1.000 |

95% upper bound on the hard-item error rate: 1.5% (0 of 200). The baseline score on our planted set (0.843) matches the official baseline on test (0.842) overall; per level 0.99 / 0.90 / 0.76 against 0.99 / 0.96 / 0.71.

**Ablation** (200 medium and hard items; the hard ones with miscalibrated or mixed axes form the n = 50 column):

| Variant | Moved axes, near (n = 50) | Hard, near | Hard, exact |
|---|---|---|---|
| Official baseline (planted, n = 500 / 1000) | 0.52 | 0.76 | — |
| No axis fit | 0.72 | 0.86 | 0.73 |
| No gate-axis fit | 0.94 | 0.97 | 0.86 |
| No bias-axis fit / no bend and tilt | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Full method | 1.00 | 1.00 | 1.00 |

The gate and bias fits partly stand in for each other: removing either one costs at most 6 points, removing both costs 28.

**Controls.** (1) *True map removed* from the grid (600 items): the matcher falls back to the nearest grid neighbour in 98% of items for θ and w0/w1, and in 100% for ε. Its loss then exceeds the 99.5% quantile of correct fits (0.76) in 98.7% of items, so the loss works as a misfit alarm. (2) Test losses match dev (median −0.51 vs −0.53; max 0.73 vs 0.81): no test item looks off the grid.

## Real samples (Tasks 1 and 3)
**The misfit alarm fires on all real data.** The best loss is 2.33 for Wong 2020, 2.20 for Oh 2021 and 1.86 for the QMC reference, against at most 0.81 for any simulated item (one of 60 dev items exceeds the 0.76 threshold). The noise-free QMC spectrum also trips the alarm, so noise statistics alone do not explain it. The best and fifth-best maps differ by at most 0.026 in loss (0.013 / 0.026 / 0.015 for the three panels). Best maps (`submissions/real_samples.csv`): Wong θ 1.08°, ε 4, w0/w1 0.7; Oh θ 1.00°, ε 6, w0/w1 0.7. θ is not constrained (across the three panels the five best maps cover the whole grid, 1.00–1.10°, and ε 4 to 8), and the best ε for Wong moves from 4 to 8 to 10 as the energy window shrinks from 75 to 40 to 15 meV, so we give these as the least-bad grid points, not as measurements. The same matcher places the QMC spectrum (parameters θ 1.05°, ε 6, w0/w1 0.8) at ε 10, w0/w1 0.9, the direction the split bias predicts. The share of fillings with a peak pinned within 4 meV of E_F is 0.74 for QMC, 0.34–0.64 for IPT and 0.16 / 0.05 for Wong / Oh, so pinning cannot be read from these maps. The fits sit at the 8 meV broadening limit and mostly prefer w0/w1 = 0.7.

**The feature that decides it: the branch split at neutrality** (Fig. 2).

This is the distance between the strongest peaks above and below E_F at |ν| ≤ 0.15, searched within |E| ≤ 39.5 meV. Being a difference of two peak energies it is free of any bias offset, and it uses the filling axis only to locate neutrality, so it needs none of the per-map axis fit.

```{=latex}
\noindent\begin{minipage}[t]{0.31\textwidth}\vspace{0pt}\includegraphics[width=\linewidth]{figures/fig2_gap.png}\\[-2pt]{\footnotesize Fig.\ 2. Spectra at neutrality ($|\nu|\le0.15$), smoothed 2.5 meV.}\end{minipage}\hfill
\begin{minipage}[t]{0.66\textwidth}\vspace{4pt}\small
\begin{tabular}{@{}p{0.60\linewidth}p{0.36\linewidth}@{}}\hline
Source & Split (meV)\\\hline
IPT f spectrum, 86 maps & $3.6+282/\varepsilon$, $+\,\theta$, $w_0/w_1$ terms ($R^2=0.98$)\\
IPT f+c, $\varepsilon=6$, $w_0/w_1=0.8$, $\theta$ 1.04 / 1.06 & 49.0 / 47.2\\
QMC (Crippa, THF, 11.6 K), same parameters as $\theta$ 1.05$^\circ$, $\varepsilon$ 6 & 27.5\\
QMC: 8-band 5.8 K; 0.15\% strain; 46 K; ordered K-IVC 5.8 K & 25.2; 30.0; 28.5; 27.4\\
Wong 2020 (low-res / high-res); Oh 2021 & 45.6 / 46.0; 48.5\\\hline
\end{tabular}

\vspace{4pt}The QMC set is a matched comparison. The THF parameters printed in Rai, Crippa et al.\ (PRX 14, 031045, 2024), $U=57.95$, $V=48.33$, $W_1=44.03$, $\gamma=-24.75$ meV, equal the IPT-grid parameters at $\theta=1.05^\circ$, $\varepsilon=6$, half way between grid points. That these numbers describe the supplied files is our inference; the files do not state it. Smoothing from 1.5 to 4 meV changes the split by up to 3 meV for data and QMC, and up to 7 meV for IPT. The IPT split depends weakly on $\theta$ but rises with $w_0/w_1$ (45 / 50 / 59 meV at 0.7 / 0.8 / 0.9). QMC real-axis spectra come from analytic continuation, which can move peak positions by a few meV. Six of the 86 maps, all at $\varepsilon=4$, reach the edge of the $|E|\le39.5$ meV search window at 79.0 meV, so the steep end of the relation is a lower bound.
\end{minipage}
```

**What this means.**
1. *Solver bias.* The organisers already state that IPT makes the pinned windows narrower and the resets earlier; the split at neutrality puts a number on the same bias. With identical parameters, IPT gives 49 meV and QMC 27.5 meV. Read through the IPT relation, the QMC spectrum at ε = 6 looks like ε ≈ 12 (extrapolated beyond the grid, which ends at 10). Any ε read from an IPT fit carries this bias.
2. *Consistency.* Wong 2020 and Oh 2021 (same device, per the organisers; the papers report 1.06° and 1.13°) agree within 3 meV, and IPT at w0/w1 = 0.8 reads both as ε ≈ 6.1 to 6.8.
3. *Missing physics.* Across the QMC variants (strain, 46 K, K-IVC order, 8-band model) and two estimators (|ν| ≤ 0.15 average, or the single column nearest ν = 0), the split stays within 19–33 meV. None reaches 46–49 meV. Either the interaction in the samples is stronger than in the THF parameters at ε = 6, or the measured split contains a contribution that the symmetric single-site model lacks (for example tip-induced band bending). This is the most direct test we can propose: compute QMC at ε = 4 and check whether its split reaches 46 meV.

## Limits
The exact answers are closed-world: they are no evidence that the method reads real samples, and the alarm says it does not. Of the real samples supplied we fitted only the two STM dI/dV maps (Wong 2020, Oh 2021). The calibration search box was chosen to contain the published generator ranges. No new solver runs; the QMC sets cover one (θ, ε) point.

## Reproduce
```{=latex}
\scriptsize
```
`bash run_all.sh` (public code, MIT). Data: the organisers' Hugging Face dataset `omniscale-ai/cascade-hunters`, not redistributed. Theory: IPT grid with THF parameters from Călugăru et al., Low Temp. Phys. 49, 640 (2023), arXiv:2303.03429; QMC sets supplied by L. Crippa (Rai, Crippa et al., PRX 14, 031045, 2024); the 8-band set is by Datta et al. (Nat. Commun. 14, 5036, 2023). Experiment: Wong et al., Nature 582, 198 (2020), Zenodo 10.5281/zenodo.3653524; Oh et al., Nature 600, 240 (2021), Zenodo 10.5281/zenodo.5722484. Method sources: Owen 1996 (template banks, Phys. Rev. D 53, 6749); Bolton et al. 2012 (redshift fitting, Astron. J. 144, 144); Cappellari 2017 (pPXF, Mon. Not. R. Astron. Soc. 466, 798). Nearest earlier work on moiré microscopy: Sobral et al., Nat. Commun. 14, 5012 (2023); Tanksale and Stauber, arXiv:2602.18890 (2026).

*AI use: Claude (Anthropic) wrote the code, ran the analysis and drafted this text under human direction.*
