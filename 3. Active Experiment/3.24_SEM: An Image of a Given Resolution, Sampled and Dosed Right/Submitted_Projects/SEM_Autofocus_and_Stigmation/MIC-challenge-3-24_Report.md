---
title: "Perturb · Fit · Expose: model-based SEM setup in ~1 s of simulated instrument time"
subtitle: "Challenge 3.24 · SEM resolution, sampling and dose · known-perturbation autofocus and autostigmation, Rose-criterion dose planning (solver `rose_adaptive`)"
geometry: "margin=1.3cm,top=0.9cm,bottom=1.1cm"
fontsize: 9pt
documentclass: extarticle
header-includes: |
  \usepackage{enumitem}
  \setlist{nosep,leftmargin=1.3em}
  \usepackage{titling}
  \setlength{\droptitle}{-1.5cm}
  \pretitle{\begin{center}\Large\bfseries}
  \posttitle{\end{center}\vspace{-0.6em}}
  \predate{}\postdate{}
  \usepackage{titlesec}
  \titlespacing*{\section}{0pt}{0.7em}{0.25em}
  \setlength{\parskip}{0.3em}
  \usepackage[font=small,skip=2pt]{caption}
  \setlength{\intextsep}{4pt}
  \setlength{\textfloatsep}{4pt}
  \setlength{\floatsep}{4pt}
---

**Problem.** Set up a scanning electron microscope (SEM) automatically. Each run starts out of focus and astigmatic (blur stretched in one direction). The goal is one final image that resolves the target feature size d_target (S1-a: 2 nm at 15 kV, S1-b: 4 nm at 5 kV, S1-c: 10 nm at 15 kV), uses 2–3 pixels per d_target, and reaches a contrast-to-noise ratio CNR ≥ 5, in as little instrument time t as possible (score 1/(1 + t/60)). In an SEM, focus is set by the working distance (the objective lens's focal setting), and the image is scanned pixel by pixel: probe current × dwell time = electrons per pixel. Test bed: the challenge's digital twin of a GeminiSEM 500, a simulator driven through the instrument's SmartSEM control-software interface.

**Approach.** Instead of searching (focus sweeps, trial exposures), we change the instrument by small *known* amounts and fit physical models to how the image responds. Focus and astigmatism come from a **spectral OTF fit**. SEM imaging is incoherent: the image is the specimen signal blurred by the probe's intensity profile, so the optical transfer function (OTF) is the Fourier transform of that profile (no phase-contrast transfer as in TEM). It says how strongly the beam passes on image detail of each size (spatial frequency); a blurred beam passes less fine detail. "Spectral" means the fit works on the images' power spectra, i.e. their content per spatial frequency, independent of where features sit. The fitted model returns the corrections directly. The solver name `rose_adaptive` stands for Rose-criterion dose plus an adaptive safety check.

![](docs/figures/overview.png){width=86%}

# Method

- **Perturb: through-focus pairs.** Two images taken at known focus offsets above and below the current focus (working-distance offsets ΔWD = ±6 µm coarse, then ±0.6 µm fine). Comparing them separates blur caused by the beam from structure that belongs to the specimen (phase diversity). Four images (six when the guard fires, 30 % of runs); no training data (Fig. 1).
- **Fit: spectral OTF model.** Defocus removes fine detail (high spatial frequency k) in all directions; two-fold astigmatism A1 removes more in one direction φ. We compute the power spectra of both images per direction and fit the OTF of a physical probe model:
  $|H(k,\varphi)|^2=[\mathrm{jinc}(2\pi k\alpha\rho(\varphi))\,e^{-2\pi^2s_0^2k^2}]^2$.
  - Symbols: α beam convergence semi-angle · ρ(φ) effective defocus in direction φ, set by defocus z and astigmatism A1 · s₀ small fixed residual blur · jinc the transfer function of a uniform disc-shaped probe.
  - The unknown specimen pattern is common to both images and drops out of the fit. Output: focus error z₀, astigmatism (A1ₓ, A1ᵧ) and their uncertainties.
- **Guard (the "adaptive" in `rose_adaptive`).** If coarse and fine estimates disagree (> 0.45 µm), astigmatism is large (|A1| > 0.70 µm) or the uncertainty is high: one extra image pair and a joint refit.
- **Correct.** Focus: set the working distance to the fitted z₀. Astigmatism: one stigmator step computed from a calibrated response matrix (how much A1 changes per % of stigmator). After a probe-current change: a small predicted refocus, Δz = f·Cs·(α₁² − α₂²), f = ½ (Cs spherical aberration; tuned factor: f = 0 gives the same worst case, f = 1 a worse one).
- **Expose: Rose criterion (the "rose").** Image noise is shot noise: a pixel that receives n electrons fluctuates by √n. A feature with contrast C is reliably visible when
  CNR = C·√(ε·n) = K·√n ≥ 5 (A. Rose, Journal of the Optical Society of America 38, 196, 1948; SEM threshold-current equation, Goldstein et al.).
  - Symbols: ε detector efficiency · K = C·√ε, a specimen-and-detector constant (here fitted once per task on the twin) · n = I_p·t_dwell/e electrons per pixel · e elementary charge · I_p probe current · t_dwell time per pixel.
  - Plan: required n = (5 × 1.2/K)², with a 20 % safety margin. Pick the fastest scan whose required current stays within the instrument's limit, then set the probe current and check the readback.
- **Sample.** Pixel size d_target/2.4 (set by magnification at a fixed pixel count, so frame time is unchanged), inside the allowed range d/3 to d/2.
- **Configure.** All instrument numbers live in one configuration profile (YAML text file) (current range, scan timing, stigmator matrix, α); each task in one task file. `sem_s1.calibrate` measures α and the stigmator matrix with the same known perturbations (on the twin: α within 2.2 %).
- **Two profiles.** **A, twin:** up to 30 nA probe current (our cap; the twin allows more), for score. **B, real-tool currents, twin optics:** 8.67 nA (15 kV) and 5.06 nA (5 kV), the real GeminiSEM 500 at its default setting; stigmation checked with one verification pair; optics calibrated on twin images, probe size from the twin.

![Fine through-focus pair (S1-a, seed 0) and their power spectra: the long axis (dashed) turns between −0.6 and +0.6 µm, the two-fold astigmatism signal the OTF fit uses. Right: final frame.](docs/figures/fine_pair.png){width=94%}

# Benchmark scores

Held-out test runs: random instrument states (seeds) 70–199, 130 states × 3 tasks, not used for tuning (seeds 0–69). Caveat: `rose_speed`, whose focus settings `rose_adaptive` keeps, had already run on 70–199.

| Controller | Pass | Score (95 % confidence interval) | Time (s) | Images | worst d50 / target† | min CNR | I_p (nA) |
|:-----------------------|------:|:--------------------------|----:|----:|---------:|----:|-------:|
| `analytical_rose`, our first controller\* | 143/150 | 0.928 | 1.64 | 7.1 | 1.69 | 5.87 | 5–35 |
| `rose_speed`, fixed current table | 390/390 | 0.9814 (0.9812–0.9817) | 1.14 | 5.6 | 0.92 | 5.49 | 25–30 |
| **A: `rose_adaptive`, twin** | **390/390** | **0.9814** (0.9812–0.9816) | 1.14 | 5.6 | 0.92 | 5.58 | 27–30 |
| **B: `rose_adaptive`, real-tool currents** | **390/390** | **0.9673** (0.9669–0.9678) | 2.03 | 6.6 | 0.47 | 5.59 | 3.7–8.0 |

\* Seeds 0–49 (tuning seeds), not held-out. † d50: probe diameter containing 50 % of the beam current, as scored.

- Every run passes: 130/130 per task (95 % lower bound 97.1 %); worst CNR above 5.
- "Resolution" as scored is the twin's probe diameter d50, not measured on the image; it can be smaller than a pixel.
- `rose_adaptive`, not `rose_speed`, is the submission (same score): its current follows from the Rose criterion instead of a fixed table, so the same code runs under profile B's limits; plus the guard.
- Ablations (tuning seeds): no guard, 2/70 S1-a runs fail; refocus f = 1: worst S1-a 1.84 nm against 1.62 nm.

# Limitations

- **Timing.** Simulated instrument time; no command latency or settling.
- **Uncertainty.** Fit error underestimated 1.4–2.5× (12 synthetic tests on the model's own forward model).
- **Statistics.** S1-a and S1-c share instrument states. Profile B is not blind: its verification pair was added after two held-out S1-a runs failed.
- **Not modelled.** Lens hysteresis, charging, contamination, beam shift after a current change; contrast K fixed per task (20 % margin).

# Outlook

- **Physics:** full probe model (source, chromatic, diffraction terms); contrast K measured in situ from the focus pairs, final CNR check.
- **Real instrument:** hysteresis-safe focusing, settle times, beam re-centring after current changes; frozen configuration on fresh seeds 200–399, then the real GeminiSEM.
- **Other tools:** copy the profile, run `sem_s1.calibrate`; other vendors: a four-call adapter. Code, README and the 2-min video `MIC-challenge-3-24_Video.mp4`: in the submission archive.
