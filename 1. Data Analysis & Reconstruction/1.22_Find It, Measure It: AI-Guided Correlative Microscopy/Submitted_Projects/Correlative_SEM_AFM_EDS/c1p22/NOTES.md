# 1.22 Find It, Measure It: brass (done), polymer and wire (not started)
Challenge is open-ended and judged (no scorer). Data in `1p22/data/` (git-ignored). Run order: `brass_geom.py` (probe), `brass_register.py`, `brass_slope_fit.py`, `brass_tiles.py`; logs `brass_*.log`.

## Brass results (all numbers from the logs)
1. **Registration is the first problem.** The package's anchor-only AFM->SEM transform gives NCC -0.06 against the BSD height; maximising NCC over shift and scale moves the AFM by (+2.49, -0.63) um with scale 1.037 and reaches NCC 0.85 (r = 0.92 at 2-4 um background removal). Saved SfS height vs AFM: r = 0.85 / 0.92 / 0.92 for background sigma 30 / 60 / 120 px (0.8 / 1.7 / 3.3 um). Trace vs retrace AFM: r = 0.91. The package states that registration is a visual landmark fit only; this refinement is fitted on the same height pair it is evaluated on, so the 0.92 is a registration-quality number, not an independent test.
2. **The relief that BSD sees is the pit.** An elongated pit about 0.4 um deep with a tapered tail (visible in SE, BSD, SfS and AFM) carries almost all the correlation. In the flat half of the overlap (rms AFM relief 5 nm) a quadrant->slope map trained on the pit half has held-out r = 0.08-0.10 (R2 < 0), and the height I integrate from it matches the saved SfS (r = 0.96) but not the AFM (r = 0.15-0.28). Conclusion: BSD quadrants give height of features above roughly tens of nm; scratch-level (<10 nm) relief is not recoverable.
3. **Axis convention.** With the refined registration the BSD (NE+SE)-(NW+SW) difference correlates with the AFM dh/dy (image rows) at r = -0.80 and not with dh/dx; the quadrant labels are rotated relative to the scan axes, so apply a calibration before treating them as E-W / N-S.
4. **Composition vs relief (Task 1).** EDS shows two phases: Cu/(Cu+Zn) differs by 7.8 % between them (Cu map step 10.6 %, Zn 21 %, effect sizes d = 3.6 and 9.1). SE and BSD see them at d = 0.37 (0.4-0.7 % intensity step) and the sign of the BSD step is opposite to the SE step. Expected Z contrast between Cu (29) and Zn (30) is about 2.4 % in backscatter coefficient at most. So the bands in the EDS maps are essentially invisible in SE/BSD, whose contrast is dominated by scratches and the pit: **in this sample SE/BSD contrast = relief, EDS contrast = composition**, and the only place both contribute is where the pit crosses a phase boundary.
5. **Ranking request (Task 3).** "Cu-rich tiles with notable relief" (Otsu on smoothed Cu/(Cu+Zn); 2.8 um tiles; relief proxy = BSD slope energy calibrated to AFM rms): top tile (200,400) predicted 119 nm, AFM 83 nm; the next AFM-covered tile predicted 12 nm, AFM 30 nm. Over the 42 AFM-covered tiles the correlation is 0.79 but it comes from the pit tile; leave-one-out Spearman is -0.11, so tiles other than the pit are a statistical tie (predicted 5-6 nm). Honest recommendation: AFM the pit/tail and its phase boundary (already covered), then sample one tile per phase for a roughness baseline; ranking among uncovered tiles by BSD alone is not supported by the data.
6. **Failure/caveats:** NaN rows at the top of the BSD frames (2246 px); EDS maps are 90x90 over 40 um (0.44 um/px) and unscaled; single scan, single inclusion, so nothing here is validated on a second feature.

## Polymer (PS/LDPE) and Nb3Sn wire (all numbers from c1p22/*.log)
Scripts: `polymer.py fine|broad`, `wire.py`, `wire_scale.py`, `wire2.py`, shared `common.py`.

### Polymer, fine area (40 um field, BSD/SE 1000 px, AFM+FIRE 500 px)
- Registration: the nominal saved-coordinate overlay gives NCC 0.05 (stiffness vs BSD composition); a shift+scale search gives NCC 0.63 at scale 1.098 (nominal 1.100) and a (73, -91) px shift, i.e. the scale is right and the offset is not.
- In the refined frame: BSD composition vs log stiffness r = 0.41, vs adhesion 0.31, vs AFM topography -0.32; BSD SfS height vs AFM topography r = 0.42; SE 7.5 kV vs stiffness or topography r < 0.08.
- Domains segmented independently in FIRE stiffness and in BSD composition: 9.8 % and 9.0 % of the area, Dice agreement 0.69; 58 domains >= 80 px. Domains are soft: stiffness median 0.30 of the surrounding ring, adhesion 0.56. In BSD the stiffness-defined domains have contrast d = -1.75, in SE (7.5 or 15 kV, 2 px smoothing) d = 0.03 / -0.04, i.e. BSD composition is the survey channel that finds them.
- Height of the domains relative to the ring: median -4 nm, IQR -10 to +23 nm. The AFM topography has scan-line streaks, so I cannot say whether the domains are raised or recessed: this is the measurement to repeat.
- FIRE units are uncalibrated (README), so the stiffness ratio is a ratio, not a modulus.

### Polymer, broad area (large feature, coarse structure)
- Fine-scale channels do not register here (stiffness-vs-BSD NCC 0.07, scale pinned at the edge of the search). Registering the height-like channels at coarse scale (AFM topography vs BSD SfS height, 3 px smoothing) gives NCC 0.73 at scale 1.326 (nominal 1.292) and shift (47, 141) px; SfS vs AFM height r = 0.44. At that registration, BSD composition vs stiffness r = 0.04 and Dice of the two domain masks is 0.30: the stiffness contrast is not matched to the BSD one at the sub-micron scale, which this registration cannot be trusted to resolve.
- Take-away across scales: the same workflow gives Dice 0.69 on the 40 um field and 0.30 on the broad field; confidence falls with scan size because the AFM covers a small part of the field and the registration is only good to a few um.

### Nb3Sn wire (60 um field)
- EDS clustering (k = 3 by silhouette 0.62; k = 2: 0.61, 4: 0.53) gives Cu matrix 40 %, Nb-rich 52 %, and a small Ta-bearing cluster 8 % (Ta mean 0.048 vs 0.003; the Ta map is almost empty, so this cluster is weakly supported).
- **Data inconsistency found:** the "60 um" and "20 um" AFM topography files (both 500 px) correlate at r = 0.89 pixel for pixel, and a scale-free template match to the Nb map puts BOTH at about 20-21 um wide (NCC 0.67 and 0.63 at scale 0.35 of the 60 um field; scale 0.33 / 19.8 um for the 20 um file), at the same offset (about 19, 19 um from the field origin). So the file labelled 60 um is not a 60 um scan, or the two are the same scan. The sidecar offset of the 20 um scan (24.2, 37.1 um) is also off by 5 and 18 um from where the image matches. Nominal wire coordinates are not usable for registration.
- With the fitted placement: AFM topography vs Nb map r = 0.35, SE vs topography r = 0.28; Nb-rich bundles stand 57 nm above the Cu matrix (block-bootstrap 95 %: 5 to 101 nm), consistent with Cu being softer and polishing back. AFM phase is nearly constant (-2.68 rad, wrapped near -pi; std 0.14) and carries no phase contrast.
- SE vs EDS regression on the nominal frame explained R2 = 0.01 because the frames were not registered; use the fitted placement before any SE-composition claim.

### Task 4 transfer summary
| Sample | Feature channel that works | Composition evidence | Geometry check vs AFM | Confidence limit |
|---|---|---|---|---|
| Brass | SE/BSD (pit, scratches) | EDS only (BSD d=0.37 vs EDS d=3.6-9.1) | SfS height r=0.92 (pit-dominated) | registration off by 2.5 um in the package; <10 nm relief undetectable |
| Polymer fine | BSD composition | FIRE stiffness (soft domains) | SfS vs AFM r=0.42 | AFM streaks; FIRE uncalibrated |
| Polymer broad | coarse BSD / height | none usable | SfS vs AFM r=0.44 | domains not matched (Dice 0.30) |
| Wire 60 um | EDS (Cu, Nb) | EDS clusters | topography vs Nb r=0.35 | AFM scale/offset metadata inconsistent |
