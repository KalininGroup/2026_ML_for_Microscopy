MIC Hackathon 3 · Challenge 3.21 TwinLitho · host: K. Elibol, MPI-FKF

# Threshold-aware inverse dose design for electron-beam lithography

**Prathamesh Patil** · Team Single Electron · TU Wien

**Website, live demo and video: [prathampatil.github.io/twinlitho-inverse](https://prathampatil.github.io/twinlitho-inverse/)**  
Code: [github.com/prathampatil/twinlitho-inverse](https://github.com/prathampatil/twinlitho-inverse)  
Monte Carlo: [github.com/prathampatil/buried-bse](https://github.com/prathampatil/buried-bse)

Electron-beam lithography writes a pattern by depositing dose; electron scattering blurs it, and the resist develops wherever exposure crosses a threshold. The inverse problem is to find a bounded dose map that prints a given target. TwinLitho \[1\] scores this on 80 × 80 targets (0.5 nm pixels, 1–4 nm features) by IoU, on held-out layouts, never-seen bowties, a shifted process the planner isn't told about, and (in v2) an evaluation portal that also rounds the dose to whole dwell ticks. We replace the host's squared-error objective with a **threshold-aware margin loss**, reuse it in a solver, a label-free CNN, a fast-writing planner and a process-robust planner, and close the loop with two calibration prints. **On the project website ([prathampatil.github.io/twinlitho-inverse](https://prathampatil.github.io/twinlitho-inverse/)) you can draw or upload your own pattern and compare both planners live in the browser, and watch the 2-minute video.**
- **0.32 → 0.93**: Held-out mean IoU, host physics baseline vs. margin solver (host v1)
- **0.756 → 0.982**: Portal default case (SEM PMMA/Si, bowtie 2026, 10 pA), host vs. robust planner
- **0.45 → 0.83**: Sealed test, lab errors + unknown drift: open loop vs. calibrate + robust
- **−25 %**: Median write time, fast planner on 96 unseen layouts, IoU 0.979 → 0.980

## Approach

1.  **Margin loss.** The host baseline drives exposure toward 1.4 × target with squared error. Because development is a threshold, only which side of it each pixel lands on matters. We penalise a pixel only when it is on the wrong side or within a margin m = 0.10 of it (smooth hinge softplus(k·z)/k, k = 24, dose cost 1e-3), solved with bounded L-BFGS-B \[2\] using the simulator's adjoint. Tuned on validation seeds only. Resist-image costs are the analogue in optical inverse lithography \[3\].
2.  **One interface for every simulator.** Each engine (host v1, host v2, a shifted process, a PyTorch copy) answers `forward(dose)` and `adjoint(residual)`, so the same loss runs everywhere, including CNN training and the v2 portal export, where the dose is snapped to the dwell-tick grid so planned and delivered scores match.
3.  **Physics-loss CNN.** A small U-Net trained with no dose labels by back-propagating the margin loss through the differentiable simulator, as in label-free neural ILT \[4\]. Optionally 20 solver steps refine it.
4.  **Fast writing.** Remove the faintest shots and re-solve, keeping only cuts that hold the portal IoU (cf. shot-count reduction \[5\]); order shots shape by shape to shorten blanked jumps.
5.  **Robust planner.** Plans against 9 processes (dose ×0.9/1.0/1.1 × blur ×0.9/1.0/1.3), minimising a soft worst case, in the spirit of process-robust ILT \[6\].
6.  **Closed loop.** Print a fixed calibration pattern twice (dose 1.3 and 2.2; one threshold print cannot separate a dose error from a blur error), fit drift, gain and blur by grid search (~1 s), then plan robustly around the fit. In-situ feedback has precedent in EBL \[7, 8\].

## Results

**Table 1. Host v1 benchmark (mean IoU).** Our reproduction of the host's baselines matches their reference CSV exactly.

|                                        | Held-out  | Bowties   | Shift     | ms/layout |
|----------------------------------------|-----------|-----------|-----------|-----------|
| Host physics, 35 steps                 | 0.320     | 0.795     | 0.082     | 52        |
| Host ML                                | 0.207     | 0.794     | 0.097     | 1–12      |
| **Margin solver**                      | **0.928** | **0.979** | 0.198     | 45        |
| **Physics-loss CNN**                   | 0.949     | 0.935     | 0.222     | 13        |
| **CNN + 20 steps**                     | **0.954** | **0.985** | 0.223     | 31        |
| One calibration print (extra exposure) |           |           | **0.818** | 49        |
| Oracle, true process known             |           |           | 0.830     |           |

### Host v2 portal

On the portal's default case (SEM PMMA/Si, bowtie seed 2026, 10 pA) the host scores 0.756, we score 0.967, and 0.982 with the robust planner, verified with the portal's own JavaScript. Over an unseen sweep (4 instrument presets × 8 shape families × 3 new seeds) the host scores 0.56 on its own shape families and 0.70 on crosses, L-bends, letters and polygons; we score 0.955 and 0.978. Per shape family on unseen portal layouts the host ranges from 0.34 (dots) to 0.83 (bowties) and we range from 0.92 to 0.99, on all 13 families including five the host never generates (Fig. 1; README `compare_all.png`, `before_after_all.png`). The planner runs unchanged on all four host processes; over 63 unseen layouts each, host → ours is 0.44 → 0.93 (SEM, PMMA), 0.52 → 0.96 (SEM, HSQ), 0.71 → 1.00 (STEM, PMMA) and 0.84 → 1.00 (STEM, HSQ), never below the host on any layout. Stress, robust and closed-loop tests use SEM PMMA/Si.

![Target, dose and printed result for the host and for our planner on a dot array and the portal bowtie](summary_src/fig.png)

**Figure 1. Host vs. ours on the v2 portal.** Columns: target, host dose, host print, our dose, our print (SEM PMMA/Si, 10 pA, doses after dwell-tick quantization). The host plan misses the rim of every feature (orange); the margin loss pushes edge pixels past the development threshold. Dots: IoU 0.25 → 1.00. Bowtie (portal default case): 0.76 → 0.97.

### Faster writing on the digital twin

The host's write-time model charges a 0.1 µs settle per shot, more than the dwell for a whole unit of dose, so shots, not dose, set the time. Our fast planner switches off the faintest shots and re-solves on the rest, keeping each cut only if the portal IoU holds. On 96 unseen layouts it cuts shots from 1418 to 782 and estimated write time from 292 to 223 µs (median −25 %), never losing IoU (0.979 → 0.980). The host's instrument settings are untouched and total dwell (dose) changes by under 5 % at the median, so shot noise \[9\] is not traded for speed; the saving is settle on removed shots. A second check on 60 layouts of five new shape families (spirals, combs, stars, checkerboards, wires with dots) agrees: IoU 0.975 → 0.976, time −27 %. The cost is a little robustness (about −0.01 IoU under lab errors, −0.24 on one checkerboard), so we offer it as an option, not the default. A shape-by-shape serpentine order also cuts long blanked jumps by ~40 %, which matters if a real pattern generator settles only after long jumps (our assumption; the host's score ignores order). Because write order affects charging \[10\], we do not recommend this short path.

### Stress test: is it just gaming the scorer?

We score plans with an independently written FFT simulator under physics the planner never sees: gain ±8 %, beam 25 % blurrier, half-pixel drift, 5 % shot noise, 3 % resist threshold spread, 0.5 nm acid diffusion, an 8 % exponential PSF tail, and all together (176 cases, 16 unseen layouts). We are never worse than the host (the 5 ties are 0 vs 0, 1.5 nm dots under a blurrier beam). Removing the margin lowers every row, most for a dose 8 % low (0.82 → 0.68), so the margin does real work. The limits are real too: 0.94 nominal falls to 0.69 with a blurrier beam and 0.65 with all errors combined, and the dose window for IoU ≥ 0.9 is only about ±5 %. Measured e-beam PSFs follow a power law, not a double Gaussian \[11\], so we added a power-law-tail test: with 15 % of the energy in the tail, nominal IoU falls 0.95 → 0.92 and the robust plan holds 0.94.

### Sealed robustness tests

Every setting below was chosen on validation layouts by a rule fixed in advance and frozen to a file; the test stage refuses to run without it and ran once, on new seeds.

**Table 2. Sealed test, mean IoU on 16 unseen layouts.**

|                                        | Host  | Ours, nominal | Ours, robust | Calibrate + robust    |
|----------------------------------------|-------|---------------|--------------|-----------------------|
| No error                               | 0.30  | 0.85          | 0.87         |                       |
| Random lab errors                      | 0.24  | 0.62          | **0.71**     |                       |
| Worst of 6 lab errors                  | 0.17  | 0.45          | **0.58**     |                       |
| Beam 25 % blurrier                     | 0.19  | 0.54          | **0.69**     |                       |
| Lab errors + unknown drift (−2..+3 px) | 0.23  | 0.45          | 0.49         | **0.83** (worst 0.76) |
| Time                                   | 44 ms | 37 ms         | 3.0 s        | 3.9 s + 2 prints      |

- The robust planner buys robustness at 80× the time and slightly worse results on 3 of 16 layouts (worst: an L-bend, 0.91 → 0.84); on a perfect beam it gives up some accuracy on tiny dots (1.00 → 0.94). Its gains come mostly from errors inside its own grid; on drift and diffusion they are small or none.
- **Process shift is a measurement problem, not a planning problem.** A 1 nm drift on 2 nm features ruins IoU whatever the dose. The closed loop is the single biggest gain (0.45 → 0.83) and is never worse than any open-loop method on any of the 16 test layouts.

### Monte Carlo physics check

Our own electron Monte Carlo (buried-bse, built at this hackathon) answered one modelling question: should the dose model include substrate backscatter? At 30 keV in bulk Si it gives backscatter yield η = 0.163 (energy-weighted 0.49), spread over σ ≈ 2.5 µm, with only 0.07 % of it inside 20 nm. So the benchmark's 13 nm, 18 % halo is not substrate backscatter. Real backscatter acts as a pattern-density-dependent gain change of up to ~1 + 0.49 × local density: the same kind of error as the benchmark's process shift, and one more reason to calibrate. With a secondary-electron model \[12\], SE escaping the Si add only 0.1–2 % to the resist exposure (SE yield 0.057 at 30 keV), against 49 % from backscatter, so the conclusion stands. This check changed no score; it tells us the host's short-range kernel is the right model at this scale, consistent with nanometre-scale PSFs measured in STEM-EBL \[13\].

## Negative results and failure cases

- Averaging the loss over plausible drifts (a robust ensemble) lowers validation IoU (0.45 vs 0.46) at 10× the cost: it blurs the plan instead of hedging it.
- Switching to the nominal planner for small features does not help: on 32 fresh validation layouts every feature-size threshold scored below always planning robustly (perfect beam 0.922, lab errors 0.740), and features under 2.5 nm also do better robust (0.59 vs 0.51 under lab errors).
- The worst held-out layout is a sparse array of 1.8 nm dots (IoU 0.81), close to the 1.1 nm core blur.

## Novelty and reproducibility

Each method has a precedent in optical inverse lithography \[3–6\]; our contribution is the e-beam benchmark application and its sealed tests (literature checked via the Valency corpus; notes in the repository). Host code is vendored unchanged (upstream 54b9523); splits, seeds, metrics and timing rule are the host's. All tuning used validation seeds; test stages read a frozen choice file and tune nothing. The CNN was trained on 2000 generator layouts with no bowties. Per-layout CSVs, one script per experiment, a trained model and tests are in the repository. Everything runs on a 4-core CPU in about 25 minutes.

## References

1.  K. Elibol, TwinLitho: ML for forward, inverse and digital-twin e-beam lithography, MIC Hackathon 3 challenge 3.21. [github.com/KenanElibol/TwinLitho](https://github.com/KenanElibol/TwinLitho)
2.  R. H. Byrd, P. Lu, J. Nocedal, C. Zhu, A limited memory algorithm for bound constrained optimization, *SIAM J. Sci. Comput.* 16, 1190 (1995). [doi:10.1137/0916069](https://doi.org/10.1137/0916069)
3.  J.-C. Yu, P. Yu, Impacts of cost functions on inverse lithography patterning, *Opt. Express* 18, 23331 (2010). [doi:10.1364/OE.18.023331](https://doi.org/10.1364/OE.18.023331)
4.  J. Chen *et al.*, Label-free neural networks-based inverse lithography technology, *Opt. Express* 30, 45312 (2022). [doi:10.1364/OE.472495](https://doi.org/10.1364/OE.472495)
5.  X. Wu, S. Liu, W. Lv, E. Y. Lam, Sparse nonlinear inverse imaging for shot count reduction in inverse lithography, *Opt. Express* 23, 26919 (2015). [doi:10.1364/OE.23.026919](https://doi.org/10.1364/OE.23.026919)
6.  Y. Shen, N. Jia, N. Wong, E. Y. Lam, Robust level-set-based inverse lithography, *Opt. Express* 19, 5511 (2011). [doi:10.1364/OE.19.005511](https://doi.org/10.1364/OE.19.005511)
7.  R. Dey, B. Cui, Electron beam lithography with feedback using in situ self-developed resist, *Nanoscale Res. Lett.* 9, 184 (2014). [doi:10.1186/1556-276X-9-184](https://doi.org/10.1186/1556-276X-9-184)
8.  Y. Yang-Keathley *et al.*, Real-time dose control for electron-beam lithography, *Nanotechnology* 32, 095302 (2021). [doi:10.1088/1361-6528/abcaca](https://doi.org/10.1088/1361-6528/abcaca)
9.  P. Kruit, S. W. H. K. Steenbrink, Shot noise in electron-beam lithography and line-width measurements, *Scanning* 28, 20 (2006). [doi:10.1002/sca.4950280104](https://doi.org/10.1002/sca.4950280104)
10. L. K. Mun, D. Drouin, E. Lavallée, J. Beauvais, The impact of charging on low-energy electron beam lithography, *Microsc. Microanal.* 10, 804 (2004). [doi:10.1017/S1431927604040711](https://doi.org/10.1017/S1431927604040711)
11. N. Hougs *et al.*, Measurements, simulations, and models of the point-spread function of electron-beam lithography, *Nanotechnology* 37, 485301 (2026). [doi:10.1088/1361-6528/aec1e7](https://doi.org/10.1088/1361-6528/aec1e7)
12. Y. Lin, D. C. Joy, A new examination of secondary electron yield data, *Surf. Interface Anal.* 37, 895 (2005). [doi:10.1002/sia.2107](https://doi.org/10.1002/sia.2107)
13. V. R. Manfrinato *et al.*, Resolution limits of electron-beam lithography toward the atomic scale, *Nano Lett.* 13, 1555 (2013). [doi:10.1021/nl304715p](https://doi.org/10.1021/nl304715p)
