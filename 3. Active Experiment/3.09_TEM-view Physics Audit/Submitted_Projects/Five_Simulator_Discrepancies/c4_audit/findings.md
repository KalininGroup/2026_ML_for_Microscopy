# C4 findings log (TEM-view commit pinned in TEMVIEW_COMMIT)
Each finding is also written up in the organisers' `REPORT_TEMPLATE.md` format in `reports/` (F1-F5).

## F1. `fElec` (electron scattering factor) is far from the standard parametrisations; extinction distance is fudged
- **Where:** `js/physics.js` `fElec` (l.126), `structF`, `extinction` (l.137). Used for diffraction spot intensities (ed3d.js, CBED) and extinction distances.
- **Reproduce:** `node c4_audit/probe2.mjs > c4_audit/twin_f.json; python c4_audit/ref_f.py` (reference = Peng 1996 parametrisation as shipped in abTEM 1.1.0, `PengParametrization().scattering_factor(el)(s)`, s = sin(theta)/lambda; convention checked against C f_e(0.2) ~ 1.3 A). I stripped the twin's Debye-Waller factor so only f_e is compared.
- **Result (twin/reference):**

| s (1/A) | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 | 1.2 |
|---|---|---|---|---|---|---|---|
| C | 0.56 | 0.78 | 0.94 | 1.00 | 0.87 | 0.44 | 0.19 |
| O | 0.89 | 1.08 | 1.18 | 1.18 | 0.93 | 0.45 | 0.19 |
| Si | 0.48 | 0.83 | 1.09 | 1.21 | 1.07 | 0.54 | 0.23 |
| Ti | 0.47 | 0.89 | 1.13 | 1.19 | 0.98 | 0.48 | 0.22 |
| Sr | 0.49 | 1.05 | 1.31 | 1.37 | 1.12 | 0.57 | 0.27 |
| Au | 1.12 | 1.44 | 1.60 | 1.59 | 1.26 | 0.63 | 0.31 |

  Errors range from -81 % to +60 %. Light-element f(0) (which sets the mean inner potential V0 = 47.88 F(0)/Vc) is about half the reference: for Si the twin's f(0)=2.8 A vs 5.8 A.
- **Extinction distances** (200 kV, no absorption; twin vs same two-beam formula with Peng f_e): Au 111 17.9 vs 23.9 nm (-25 %), Au 200 18.8 vs 25.1, Si 111 117 vs 98.5 (+19 %), Si 220 96 vs 93.8, Si 400 122 vs 118.8, SrTiO3 110 81 vs 82, SrTiO3 100 1188 vs 3217 nm (near-cancelling reflection, 2.7x off). The code comment says xi = pi Vc/(lambda gamma F) but the code uses 3.7 instead of pi ("calibrated to Au(111) = 18 nm"): the calibration hides the f_e errors for Au but not for the other elements. Reference script: `c4_audit/ref_xi.py`.
- **Matters:** relative spot intensities in diffraction/CBED and thickness fringes are biased; a student comparing Au and Si intensities, or measuring thickness from extinction contours, gets 20-25 % errors. The code comment says "adequate for trends", which holds only mid-s.
- **Fix:** use a tabulated parametrisation (Peng/Lobato/Kirkland, a few Gaussians per element) for f_e, keep Debye-Waller separate per element, and use pi in `extinction`.

## F2. `dose` has no effect on TEM images (no shot noise) and is silently clamped at 20000
- **Reproduce:** `python c4_audit/noise_probe.py` (kit; au, 200 kV, 20 nm FOV, defocus -60 nm).
- **Result:** two acquisitions at the same settings are bit-identical (std of the difference = 0), and the image at `dose=50` is identical to the one at `dose=1e5` (mean 0.9834, std 0.4137 for both). `tem.state()["dose"]` reads 50 and 20000 respectively, so a request for 1e5 is silently clamped to 20000. In `mode="diff"` the dose does change the pattern (spots vanish at dose 5), so the behaviour differs between modes.
- **Should happen:** shot noise is Poisson with variance equal to the mean counts per pixel, so var/mean = 1 at every dose (check `var(A-B)/2 / mean(A)` on counts); the README of C3 says the organisers added Poisson noise afterwards for their CTF cases (integer counts, mean = dose), which is the only reason their images are noisy.
- **Matters:** someone using TEM-view to test an algorithm at low dose, or a student learning that SNR scales with dose, gets noise-free images. I hit this myself: my C3 self-scoring labelled images "dose 50/200/1000" but they were noise-free; adding Poisson noise by hand lowered my CTF self-score from 96.9 to 95.7 (seed 1) and 95.6 to 94.3 (seed 2), most at dose 50 (96.4 -> 93.2, 95.1 -> 92.1).
- **Fix:** apply Poisson noise in the TEM acquisition (or raise an error / warn when `dose` is ignored), and report clamping.

## F3. Forbidden reflections appear in Au [001] diffraction
- **Reproduce:** `python c4_audit/forbidden_probe.py` and `python c4_audit/forbidden_int.py` (mode diff, au, 200 kV, camera 800 mm, dose 1e6, zone [0,0,1], thickness 5 nm).
- **Result:** spots are found at |g| = 0.346 1/A (110 type) and 0.77 1/A (310 type), both forbidden for fcc (h,k,l mixed parity). Peak heights: 110 about 9e4 vs 200 about 4.3e7 (0.2 %), 310 about 1e4 (0.02 %). The same test on Si [001] and [011] gives no forbidden spots (and no 200, correctly).
- **Should happen:** for a perfect fcc crystal, F(hkl)=0 for mixed parity kinematically and in the full dynamical solution (the centring translation is exact), so these spots should be absent except from surface/shape/strain effects.
- **Matters:** small intensity (0.2 %), but they are visible on a log display and they break spot-indexing algorithms that rely on systematic absences (my own C3 diffraction matcher had to tolerate them). Probably a finite-particle or 2D-projected-lattice approximation for `au`; low severity.
- **Fix:** if the Au pattern is built from a projected 2D net, use the 3D `CRYST.au` structure factors (as for Si) or document the approximation.

## F4. HAADF image of SrTiO3 ignores specimen thickness (BF and TEM of the same specimen respond)
- **Reproduce:** `python c4_audit/thick_all.py` (stem, sto, 200 kV, 25 mrad, 3 nm FOV, `thickness_nm` = 5, 20, 80; also run in the order 80, 5, 40 to rule out a stale cache).
- **Result:** `state()["thickness_nm"]` follows the setting, but the HAADF image is identical (mean 0.05942, std 0.06078) at all thicknesses. In the same specimen BF changes (mean 0.993, 0.951, 0.801; std 0.009, 0.047, 0.098), as do TEM and diffraction (mean 3.50e5, 3.42e5, 2.86e5). HAADF of `au` does grow with thickness (mean 0.0255, 0.0551, 0.1402 for 5, 20, 80 nm).
- **Should happen:** incoherent high-angle intensity is proportional to the number of scatterers along the beam (thickness) at low thickness, which is the basis of thickness/atom-counting measurements; it cannot be independent of t.
- **Matters:** a student or someone testing thickness-dependent quantification on SrTiO3 gets a constant HAADF signal and would conclude the signal is thickness independent. Silent: no warning from the kit.
- **Fix:** probably the sto grain-boundary specimen takes its column weights from a fixed cell; scale the splat weight by thickness (as in the `au` path, where `zExp` = 0.85 sets the sublinear growth).
## F5. Diffraction is kinematic: no double diffraction, high orders too weak, no diffuse background (from real data, 3.7 Track B)
- **Reproduce:** `python c1_trackB/load_emd.py; python c1_trackB/si_fit.py; python c1_trackB/twin_check.py; python c1_trackB/compare.py` (real Si [011] SAED, FEI Titan 300 kV, nominal L 478 mm, vs twin `mode="diff", specimen="si", kV=300, camera_length_mm=478, zone_axis=[0,1,1]` at the fitted profile).
- **Result:** real pattern: 16 of 62 indexed spots are diamond-forbidden (002, 222, 442, 600, 622) with 28 % of the indexed intensity; twin: 0. Family intensities rank-agree (Spearman 0.98) but real/twin rises from 0.55 (111) to 46-279 for g > 1.2 1/A. Background between spots / 111 peak: real 2.4 % to 0.2 %, twin 1e-4 to 1e-10. Real spots 0.011 1/A rms, twin sub-pixel.
- **Should happen:** in [011] Si, 002 is reached by 111 + 1-11 double diffraction in any crystal thicker than a fraction of an extinction distance; multiple scattering flattens the intensity distribution towards high orders; inelastic and thermal diffuse scattering give a smooth background of order 1 % of strong spots.
- **Matters:** anyone indexing real patterns against the twin, or using it to teach systematic absences, sees "forbidden" spots in real data that the twin says cannot exist (F3 notes the twin is kinematically correct here). Intensity-based work at high g (DW factors, thickness) is off by 1-2 orders of magnitude.
- **Fix:** optional multislice/Bloch-wave diffraction for crystals, a thickness-dependent TDS/plasmon background, a detector PSF. Draft issue text: `c1_trackB/ISSUE_DRAFT.md`.

## Checked, no discrepancy
- `wavelength(kV)`, `sigmaOf`, `gammaOf` match the standard relativistic expressions (lambda(200 kV) = 0.02508 A).
- `optics.information_limit_A` = sqrt(pi lambda Delta / 2) with Delta = 28.6 A gives 1.06 A at 200 kV, consistent.
- `Sealed` hides `Cs_um` and `scherzer_defocus_nm` from `state()`/`aberrations()`; I found no other leak of the hidden C2 misalignment in `state()`, `aberrations()` or `acquire().meta` (checked against `reveal()`). By design the knob readings stay 0 while the hidden terms are large (C3 59 um, B2 about 1.6 um), so a user cannot see the misalignment from the readings; that is the task.
- Information limit tracks the focal spread at 80/200/300 kV (1.83 / 1.06 / 0.89 A, equal to sqrt(pi lambda Delta / 2)); Delta itself (51 / 29 / 25 A) is plausible but not independently checked against Cc and dE. The Cs corrector changes Cs (12 mm to 50 um) and leaves Delta unchanged, as expected for a Cs-only corrector (python c4_audit/info_limit.py).

