# Prior work: tip estimation / blind tip reconstruction (BTR) during scanning

Updated: 2026-12-15. Prior-work scout agent (PC 1, about 13:08-13:20, short web search). [V] = agent read the page, [U] = snippet only; not re-checked by us. Licences must be re-read before reuse in the public repo. Overview: [prior work](prior-work.md).

Scout pass 2026-12-15, 13:08-13:20. Builds on `knowledge_base/concepts/open-spm-data-and-btr-code.md` (not repeated).
[V] = I opened the code/README/paper text myself. [U] = search snippet only. Hours = for one of us, numba/numpy.

## Headline
- No maintained Python/numba Villarrubia port exists on GitHub (searched repos + code for "blind tip
  reconstruction", "villarrubia", "itip_estimate_point", "tip deconvolution"). Only Gwyddion copies of
  `morph_lib.c` turn up. Port it ourselves: the original NIST code is public domain.
- ColabBTR (MIT, pushed 2026-12-12, active) is the only pip-installable Python BTR; it now has a
  deterministic, regularisation-free `masked_pixel_btr`. Usable as second leg, but heavy on full 1024^2 scans.
- Nothing found that does streaming/partial BTR or tip-change detection during a scan: that remains our gap.

## Code

1. Villarrubia routines in Gwyddion `libprocess/morph_lib.c` [V]
   URL: github.com/christian-sahlmann/gwyddion/blob/master/libprocess/morph_lib.c (old mirror; current is SourceForge SVN).
   Licence: file header says Villarrubia's code is US-Gov public domain (cite J. Res. NIST 102, 425 (1997));
   Klapetek/Necas modifications sit in a GPL project. Reimplement from the paper/this logic, do not copy GPL edits.
   What to port (772 lines C, integer heights):
   - `idilation`, `ierosion` (max/min-plus), `iopen` = dilate(erode).
   - `itip_estimate_iter` (full): for every pixel with image - open(image, tip) > thresh, call
     `itip_estimate_point`; repeat until no pixel refines. Tip only ever shrinks (outer bound).
   - `itip_estimate0` (partial, fast): only image local maxima (`useit`: max in (2d+1)^2 window,
     d = max(tip_size/10, 1), rejected if > 1/5 of window ties = flat), iterate while refinements > 20.
   - `itip_estimate_point`: refines tip0 at one image point from the dilation constraint; order matters for speed.
   - `icmap` certainty map: for each image pixel count tip-surface contacts with reconstructed surface;
     exactly 1 contact -> certain. Gives the "certified pixels / nothing to see" state.
   - Wrapper `gwy_tip_estimate_partial` (tip.c [V]) quantises heights to (max-min)/10000 integer steps and
     passes thresh/step; tip starts as a flat-topped max tip, apex at centre. Mirror this quantisation:
     integer max/min arithmetic makes the result bit-identical across runs (audit-safe).
   Verdict: ADAPT (numba port, float or int64 heights, add `y_range` to run on a row segment, return
   tip + cmap + refinement count). Effort 5-7 h incl. tests against ColabBTR `single_tip/` ground truth.
   Speed reference: Matsunaga 2023 report original BTR 0.02 s per threshold on 20 frames of 30x30 px [V].

2. Gwyddion tip.c model presets [V] (same URL, `libprocess/tip.c`, GPL)
   Parametrisations: pyramid (angle, n sides, ball radius = "contact"/"noncontact"), cone (radius, angle),
   parabola, elliptic parabola, delta. Verdict: IDEA ONLY for a parametric tip family (radius + half-angle +
   optional second apex for double tip); 1 h to write our own sphere-cone/paraboloid generator.

3. ColabBTR, github.com/matsunagalab/ColabBTR [V] (README, `colabbtr/morphology.py`, benchmarks/program.md)
   MIT, active (pushed 2026-12-12), `pip install git+https://github.com/matsunagalab/ColabBTR`, needs torch.
   API on a 2D array: `frames = torch.tensor(flat[None], dtype=float32)`;
   `tip, loss = masked_pixel_btr(frames, tip_size=(13,13), scan_mask=0)`; `surface = ierosion(frames[0], tip)`.
   Heights in input units, fast axis = columns, tip apex returned at 0, stack (frames,H,W) shares one tip.
   Method: hide 1 px per 8x8 block (cycled, not random, so deterministic), predict hidden px by opening with
   trial tip, MSE minus mean residual, AdamW, tip clamped <= 0 and recentred; early stop ~230 epochs avg.
   `scan_mask=1` for noise correlated along the fast axis (relevant for our line noise).
   Also: `differentiable_btr` (2023, L2 weight decay + CV lambda), `TipShapeMLP(x,y,t)` = time-dependent tip
   (signature only seen), `afmize`/`define_tip` simulators, `pixel_rmsd` tip metric, double/mixed-tip test data.
   Cost caveat (my estimate from code): opening uses `F.unfold`, memory ~ H*W*kH*kW*4 B per mask; 1024^2 with
   13x13 tip = ~0.7 GB per mask, 8 masks per step -> crop to <=256^2 patches/segments. Runtime not measured.
   Verdict: USE AS-IS on post-onset segments (val radius numbers, story figure); 2-3 h incl. patching and
   a determinism check (CPU, fixed threads). Not for per-line streaming.

4. differentiable_BTR (Julia), MDToolbox.jl: covered in KB. SKIP (ColabBTR supersedes).

5. KalininGroup/mic_hackathon_2 `projects/H-013` "SE(3)-equivariant joint BTR" [V README, file list]
   MIT. README claims tip RMSE 0.8 vs 2.9 nm for BTR; code is many large generated-looking modules
   (diffusion, neural CDE, SE(3)), "ARCHIVE_NOTE". Verdict: SKIP (unverified claims, no reusable core). 0 h.

6. KalininGroup/ofdspm "Outlier/Failure Detector for SPM" [V README] - no licence, last push 2025-07.
   CNN/Barlow-twins on 86x86 trace/retrace crops for rounded/damaged tip. Verdict: IDEA ONLY (trace+retrace as
   classifier input). 0 h.

7. abred/DeepSPM (BSD-3, in KB): tip-quality classifier. IDEA ONLY.

8. No public code found for: Bonagiri deconvolution net, Jozwiak RBTR, Vorselen peak-fit radius,
   Barker template-matching classifier (not checked in SI), autocorrelation double-tip detection.

## Literature

- Villarrubia, J. Res. NIST 102, 425 (1997), "Algorithms for SPM image simulation, surface reconstruction and
  tip estimation" [U; code seen via morph_lib.c]. Reference algorithm + public-domain C; certainty map; thresh
  handles noise. Use: spec for our port.
- Matsunaga et al., Sci. Rep. (2023), doi 10.1038/s41598-022-27057-2, "End-to-end differentiable BTR for noisy AFM images",
  PMC9813222 [V]. Loss = MSE(image, opening), L2 on tip, lambda by LOO-CV + 1-SE rule. At sigma 0.3 nm:
  tip RMSD 2.0 nm (Villarrubia, thresh 4 nm) vs 0.4 nm; 0.02 s vs 5.7 s per setting. Frames 30x30 at 1.5 nm/px,
  tip 10x10 px; true tip 2.5 nm apex, 10 deg. Use: noise-robust second leg, expected accuracy and the
  "Villarrubia carves noise" failure mode -> pick thresh ~ several noise sigma.
- Jozwiak et al., arXiv:1105.1472 (2011), Regularized BTR [V abstract]. Regularisation for isotropic and
  anisotropic noise, validated vs SEM on TipCheck. Use: IDEA ONLY (anisotropic = fast-axis noise; thresh per axis).
- Vorselen, Kooreman, Wuite, Roos, Sci. Rep. 6, 36972 (2016), PMC5105056 [V]. Radius from single peaks:
  fast-axis profiles, peaks >= 20 nm above neighbouring minima, parabola fit over 15 nm below apex,
  R = 1/(2a); radius distribution = normal(tip) conv lognormal(sample), ML fit; ~5000 peaks/image;
  R > 0.995 vs BTR (UNCD); tracked in 6 image sections vs sliding distance (22 -> 32 nm). Use: ADAPT as a
  cheap per-line "sharpest-top radius" feature for CUSUM (2-3 h); lower envelope / low quantile of
  per-peak radii estimates the tip. Closest published thing to streaming radius tracking.
- Bonagiri, Wang, Zhou, Zhang (UIUC), "Precise surface profiling at the nanoscale enabled by deep learning",
  par.nsf.gov/servlets/purl/10498340 [V pp. 1-3]. Encoder-decoder trained on (dilated, true) pairs of
  synthetic domes/cuboids/prisms with a fixed cone tip; deconvolves surface, does NOT estimate the tip.
  Use: IDEA ONLY (our simulator could make such pairs); SKIP for tip estimation.
- Marques-Moros et al., arXiv:2005.14542 (2020), PMC7641199, "Mirror effect ... enables tip reconstruction"
  [V abstract]. Two-step: tip-face angle from convolution error, then radius, on cubic nanoparticles;
  one-step radius is poorly determined. Use: IDEA ONLY (angle and radius are separable; fit angle first).
- Barker, Blowey, Brown, Sweetman, ACS Nano 18, 2384 (2024), doi 10.1021/acsnano.3c10597, CC BY [V pp. 1-2].
  STM tip state good/bad by template matching / cross-correlation against one reference feature, accuracy
  comparable to CNNs, no training set. Use: IDEA ONLY for double tip: autocorrelation of a feature crop
  shows a secondary peak at the ghost offset (5-40 nm); 2 h for a per-segment ghost-peak feature.
- Gordon, Junqueira, Moriarty, Mach. Learn.: Sci. Technol. (2020), arXiv:1907.13401 [U]. Real-time tip-state
  classification from partial scans; 1-2 % of a scan can suffice. Use: supports per-line/segment decisions.
- Liu, Notbohm, Carpick, Turner, ACS Nano (2010) [U]: periodic BTR during wear agrees with TEM.
  Beilstein J. Nanotechnol. 15, 22 (2024) [U]: wear evaluation from sharp structures. Patent US 11320455 [U]:
  CNN detects degraded tip mid-scan, conditions, resumes (prior art for the "alarm -> act" loop).
- Eaton AFM FAQ double-tip page; Bruker probe-artifact guide [U]: ghosts are repeated copies at a fixed
  offset; no paper found that detects them by autocorrelation (our ghost feature looks novel-ish).

## Streaming / partial BTR (synthesis, no prior code)
- Villarrubia is monotone: each new row can only sharpen (shrink) the estimate. A blunting or double tip
  is still consistent with the old sharp estimate, so a single running estimate never shows the change.
  Run it per segment (reset after a candidate change point) and compare segment tips; or keep
  per-row-block estimates and use their disagreement/residual (image - open(image, tip_prev)) as a CUSUM
  input: positive residual above thresh means the old tip cannot explain new rows (sharper or shifted tip,
  i.e. debris left), negative-only drift means broadening.
- Only local maxima constrain the tip (useit); flat stripes give no information -> report the certainty-map
  coverage per segment, matching the critique's "certified vs uncertified lines".

## Recommended order
1. numba Villarrubia port (partial + certainty map, row-range arg), test on ColabBTR single/double tip data: 6 h.
2. Vorselen-style per-line peak-radius feature + Barker-style autocorrelation ghost feature into CUSUM: 4-5 h.
3. ColabBTR masked_pixel_btr on post-onset crops for val radius RMSE and figures: 2-3 h.
4. Skip learned tip estimators (none with code that estimates the tip; H-013 unverified).
