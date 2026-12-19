# Literature-Grounded Provenance Log (Valency MCP) — TEAM ONE

Every entry below links an experimental hypothesis to a retrieved peer-reviewed paper from **Valency MCP**, its verbatim abstract excerpt, experimental conditions, and the decision informed. The underlying append-only machine log lives in [`provenance/provenance.jsonl`](provenance.jsonl).

- **Total literature-grounded decisions:** 143
- **Distinct Valency records cited:** 40
- **Breakdown by stage:** v3 · Unhobbled: 65, v2 · Native Tools: 35, Physics Control Suite: 28, v1 · Baseline: 13, v1 · Live Exploration: 1, Independent Verification: 1

---

### 1. [Physics Control Suite] Image Thon-ring power is damped by the temporal envelope E_t(k)^2 = exp(-pi^2 lam^2 Delta^2 k^4), with rms focal spread De...
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images — Hu, J, Tanaka, N (2000) [valency:11110471] ([link](https://pubmed.ncbi.nlm.nih.gov/11110471/))
- **Evidence Passage:** > the Scherzer resolution ... is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltage (deltaV) and of lens current (deltaI). Depending on the image resolution guaranteed by C(s) correction, the defocus spre...
- **Conditions / Controls:** observable=envelope_delta_sq_diff [Å^2]; base={"mode": "tem", "specimen": "bio", "kV": 200, "corrector": true, "fov_nm": 10, "defocus_nm": -10, "profile.Cc": 1.2, "profile.dE": 0.7, "profile.dVV": 1e-06, "profile.dII": 5e-07}; grid={"profile.Cc": [2.4, 4.8,...
- **Decision Informed:** Pre-registered prediction focal_spread_A(profile_Cc, profile_dE, kV, profile_dVV, profile_dII)**2 - focal_spread_A(ref_profile_Cc, ref_profile_dE, kV, ref_profile_dVV, ref_profile_dII)**2 = [3073.6861553965277, 12310.78124500557, 2047.7322681873077, 7181.011808959471, 19934.68208805633, 14921.412382994267, 2578.994105398318, 569.6211522379448, 9173.688906321586] with toleran...
- **Recorded:** `2026-12-15 16:09:25 UTC`

### 2. [Physics Control Suite] With realistic=True ('shot noise and real detectors') each image pixel records a Poisson number of electrons with mean N_e...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=noise_excess_factor [1]; base={"realistic": true, "kV": 200}; grid={"mode": ["tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "stem", "stem", "stem"...
- **Decision Informed:** Pre-registered prediction noise_excess_factor_poisson(0.7) = [1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343...
- **Recorded:** `2026-12-15 16:25:47 UTC`

### 3. [Physics Control Suite] Each exposure is an independent Poisson realisation: for two consecutive realistic exposures a, b of the same area (tem.st...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=noise_pair_excess_factor [1]; base={"realistic": true, "kV": 200}; grid={"mode": ["tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "tem", "stem", "stem", "...
- **Decision Informed:** Pre-registered prediction noise_excess_factor_poisson(0.7) = [1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343936, 1.1952286093343...
- **Recorded:** `2026-12-15 16:25:49 UTC`

### 4. [Physics Control Suite] Electron (and X-ray) counting noise is Poisson: within one realistic exposure the variance of (noisy - noise-free) in pixe...
- **Citation:** An applied noise model for scintillation-based CCD detectors in transmission electron microscopy. — Zietlow, Christian, Lindner, Jörg K N (2025), doi:10.1038/s41598-025-85982-4 [valency:39885260] ([link](https://pubmed.ncbi.nlm.nih.gov/39885260/))
- **Evidence Passage:** > The Poisson noise, arising from the quantized nature of the beam electrons, gets correlated by this convolution, which allows to reconstruct the detector PSF based on the Wiener-Khinchin theorem and the Pearson correlation coefficients under homogeneous illumination conditions.
- **Conditions / Controls:** observable=poisson_varmean_slope [1]; base={"realistic": true, "kV": 200, "dose": 100}; grid={"mode": ["tem", "tem", "tem", "stem", "diff", "cbed", "4d", "ronch", "eels", "eds", "oah", "ltem"], "specimen": ["au", "gr", "bio", "au", "au", "si", "au", "au", "...
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] with tolerance abs=0.3; equation: \mathrm{Var}[S_{noisy}-S_{ideal}\,|\,S_{ideal}=I] = g\,I\ \Rightarrow\ \frac{d\ln \mathrm{Var}}{d\ln I}=1
- **Recorded:** `2026-12-15 16:25:50 UTC`

### 5. [Physics Control Suite] A real TEM camera spreads each electron's signal over neighbouring pixels (scintillator/CCD PSF, or charge sharing in a di...
- **Citation:** Comparison of optimal performance at 300 keV of three direct electron detectors for use in low dose electron microscopy — G. McMullan, A.R. Faruqi, D. Clare, R. Henderson (2014), doi:10.1016/j.ultramic.2014.08.002 [valency:1406.1389] ([link](https://arxiv.org/abs/1406.1389))
- **Evidence Passage:** > Results at 300 keV for both the modulation transfer function (MTF) and detective quantum efficiency (DQE) are presented. Of these, the DQE is the most important in the study of radiation sensitive samples where detector performance is crucial. We find that all three detectors have a better DQE than film. The K2 Summit has the best DQE at low spatial frequencies but with increasing spatial frequency its DQE falls b...
- **Conditions / Controls:** observable=nps_high_low_ratio [1]; base={"realistic": true, "kV": 200, "mode": "tem"}; grid={"specimen": ["gr", "gr", "bio", "bio", "au", "mof"], "dose": [100, 1000, 20, 100, 100, 100]}
- **Decision Informed:** Pre-registered prediction 0.35 = [0.35, 0.35, 0.35, 0.35, 0.35, 0.35] with tolerance abs=0.3; equation: \mathrm{NPS}(f) = N\,\mathrm{NTF}(f)^2,\ \mathrm{DQE}(f)=\frac{\mathrm{MTF}(f)^2}{\mathrm{NTF}(f)^2}\mathrm{DQE}(0);\ \ R=\frac{\overline{\mathrm{NPS}}_{0.75-0.95}}{\overline{\mathrm{NPS}}_{0.05-0.25}}\approx 0.1\text{--}0.6
- **Recorded:** `2026-12-15 16:25:52 UTC`

### 6. [Physics Control Suite] The objective focal length of a magnetic lens scales as U*/I^2 (U* relativistically corrected voltage), so the rms focal s...
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images — Hu, J, Tanaka, N (2000) [valency:11110471] ([link](https://pubmed.ncbi.nlm.nih.gov/11110471/))
- **Evidence Passage:** > the Scherzer resolution in proportion to C(s) 1/4 lambda 3/4 is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltage (deltaV) and of lens current (deltaI). Depending on the image resolution guaranteed by...
- **Conditions / Controls:** observable=envelope_delta_sq_diff [Å^2]; base={"mode": "tem", "specimen": "bio", "kV": 200, "corrector": true, "fov_nm": 10, "defocus_nm": -10, "profile.Cc": 0.5, "profile.dE": 0.05, "profile.dVV": 2e-05, "profile.dII": 0.0}; grid={"kV": [80, 80, 80, 200, 2...
- **Decision Informed:** Pre-registered prediction focal_spread_A(profile_Cc, profile_dE, kV, profile_dVV, profile_dII)**2 - focal_spread_A(ref_profile_Cc, ref_profile_dE, kV, ref_profile_dVV, ref_profile_dII)**2 = [7.236922101583332e-07, -2.6557772798696533e-06, -1.3873432180844247e-08, 2.598579158075154e-06, 3.6875426303595304e-06, 9.394134394824505e-07, -4.976709533366375e-06, 3.436694896663539e-...
- **Recorded:** `2026-12-15 16:27:35 UTC`

### 7. [Physics Control Suite] The acquisition metadata optics.focal_spread_A should equal Delta = Cc sqrt((f_rel dE_FWHM/2.3548 E)^2 + (f_rel dV/V)^2 +...
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images — Hu, J, Tanaka, N (2000) [valency:11110471] ([link](https://pubmed.ncbi.nlm.nih.gov/11110471/))
- **Evidence Passage:** > the Scherzer resolution in proportion to C(s) 1/4 lambda 3/4 is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltage (deltaV) and of lens current (deltaI). Depending on the image resolution guaranteed by...
- **Conditions / Controls:** observable=reported_optics [Å]; base={"mode": "tem", "specimen": "au", "corrector": true, "profile.Cc": 1.2}; grid={"kV": [80, 80, 80, 200, 200, 200, 300, 300, 300], "profile.dE": [0.05, 1.0, 0.05, 0.05, 1.0, 0.05, 0.05, 1.0, 0.05], "profile.dVV": [0.0, 0.0...
- **Decision Informed:** Pre-registered prediction focal_spread_A(profile_Cc, profile_dE, kV, profile_dVV, profile_dII) = [240.02431172201273, 68.32340045964227, 128.75677718392762, 240.00457866292237, 29.649817313962217, 139.64783751193642, 240.00226224847296, 20.841155292196227, 147.23519836138783] with tolerance rel=0.01; equation: \Delta = C_c\sqrt{(f_{rel}\sigma_E/E)^2 + (f_{rel} dV/V)^2 + (2 d...
- **Recorded:** `2026-12-15 16:27:56 UTC`

### 8. [Physics Control Suite] The metadata optics.information_limit_A should equal d_info = sqrt(pi lam Delta/2) (Å; E_t = exp(-2) for E_t = exp(-(pi la...
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images — Hu, J, Tanaka, N (2000) [valency:11110471] ([link](https://pubmed.ncbi.nlm.nih.gov/11110471/))
- **Evidence Passage:** > the Scherzer resolution in proportion to C(s) 1/4 lambda 3/4 is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltage (deltaV) and of lens current (deltaI). Depending on the image resolution guaranteed by...
- **Conditions / Controls:** observable=reported_optics [Å]; base={"mode": "tem", "specimen": "au", "corrector": true, "profile.Cc": 1.2}; grid={"kV": [80, 80, 80, 200, 200, 200, 300, 300, 300], "profile.dE": [0.05, 1.0, 0.05, 0.05, 1.0, 0.05, 0.05, 1.0, 0.05], "profile.dVV": [0.0, 0.0...
- **Decision Informed:** Pre-registered prediction information_limit_A(focal_spread_A(profile_Cc, profile_dE, kV, profile_dVV, profile_dII), wavelength_A(kV)) = [3.9678298094282356, 2.116947832349668, 2.9060994226418377, 3.074877067503505, 1.0807593586746136, 2.345498186394184, 2.7243491809787646, 0.8028159599290444, 2.133835449085585] with tolerance rel=0.01; equation: d_{info} = \sqrt{\pi\lambda\D...
- **Recorded:** `2026-12-15 16:27:57 UTC`

### 9. [Physics Control Suite] For a thin weak-phase specimen the radial power spectrum vanishes where sin chi(k) = 0, chi = pi lam df k^2 + pi/2 Cs lam^...
- **Citation:** Fast, robust, and accurate determination of transmission electron microscopy contrast transfer function. — Sorzano, C O S, Jonic, S, Núñez-Ramírez, R, Boisset, N (2007) [valency:17911028] ([link](https://pubmed.ncbi.nlm.nih.gov/17911028/))
- **Evidence Passage:** > Transmission electron microscopy, as most imaging devices, introduces optical aberrations that in the case of thin specimens are usually modeled in Fourier space by the so-called contrast transfer function (CTF). Accurate determination of the CTF is crucial for its posterior correction.
- **Conditions / Controls:** observable=thon_zero_k_matched [1/Å]; base={"mode": "tem", "specimen": "bio", "kV": 200, "corrector": false, "fov_nm": 15, "defocus_nm": -150, "profile.CsUnc": 1.2}; grid={"kV": [80, 80, 80, 80, 80, 80, 200, 200, 200, 200, 200, 200, 300, 300, 300, 300, 300,...
- **Decision Informed:** Pre-registered prediction thon_zero_k(3, defocus_nm, profile_CsUnc, kV) = [0.2465320129363841, 0.15824470740425337, 0.3088298113224409, 0.1623997071643946, 0.26774664945066007, 0.1743244581268869, 0.29986270455590464, 0.20230422463979558, 0.33230227761639924, 0.20519116915019064, 0.4457988003928803, 0.2120349518164184, 0.33341768206828326, 0.22767324322013827, 0.355430315934...
- **Recorded:** `2026-12-15 16:30:26 UTC`

### 10. [Physics Control Suite] With the corrector on, Cs is set by aberrations(Cs_um=...)
- **Citation:** Fast, robust, and accurate determination of transmission electron microscopy contrast transfer function. — Sorzano, C O S, Jonic, S, Núñez-Ramírez, R, Boisset, N (2007) [valency:17911028] ([link](https://pubmed.ncbi.nlm.nih.gov/17911028/))
- **Evidence Passage:** > Transmission electron microscopy, as most imaging devices, introduces optical aberrations that in the case of thin specimens are usually modeled in Fourier space by the so-called contrast transfer function (CTF). Accurate determination of the CTF is crucial for its posterior correction.
- **Conditions / Controls:** observable=thon_zero_k_matched [1/Å]; base={"mode": "tem", "specimen": "bio", "kV": 200, "corrector": true, "fov_nm": 8, "defocus_nm": -10, "ab.Cs_um": 20}; grid={"kV": [200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 300, 300, 300, 300, 300, 300, 300, 80...
- **Decision Informed:** Pre-registered prediction thon_zero_k(1, defocus_nm, ab_Cs_um*1e-3, kV) = [0.3699151870181985, 0.433849512132143, 0.5638958349649076, 0.39952546485171725, 0.39926125174555993, 0.3255654121118982, 0.5638958349649076, 0.35398079983039465, 0.5268573740917845, 0.3532052843588669, 0.4161579590840692, 0.4925095474524396, 0.4592143373728104, 0.41472865363565825, 0.41228415141124736...
- **Recorded:** `2026-12-15 16:30:28 UTC`

### 11. [Physics Control Suite] For Au (fcc, a = 4.078 Å) the Bragg spots of the zero-order Laue zone lie at |g| = 1/d_hkl of kinematically allowed reflec...
- **Citation:** Accurate d-spacings from zero-order Laue zone patterns. — Le Page, Y (1992) [valency:1472752] ([link](https://pubmed.ncbi.nlm.nih.gov/1472752/))
- **Evidence Passage:** > Valid vectors from the origin spot to any spot in the plane of the film are integer linear combinations of the two selected unit vectors. Accurate lengths and standard deviations for such vectors therefore can be calculated from the least-squares results. Corresponding d-spacings can then be calculated from the vector lengths on the film and the camera constant.
- **Conditions / Controls:** observable=lattice_scale_ratio [1]; base={"mode": "diff", "specimen": "au", "thickness_nm": 10}; grid={"zone_axis": [[0, 0, 1], [0, 1, 1], [1, 1, 1]], "kV": [80, 200, 300], "camera_length_mm": [500, 1000, 1500]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] with tolerance rel=0.01; equation: r = \lambda L |g|,\quad |g_{hkl}| = 1/d_{hkl} = \sqrt{h^2+k^2+l^2}/a\ (\text{cubic}),\ \tfrac{2}{\sqrt3 a}\sqrt{h^2+hk+k^2}\ (\text{hex});\quad |g|_{meas} = r_{px}\cdot k_{px...
- **Recorded:** `2026-12-15 16:30:33 UTC`

### 12. [Physics Control Suite] For Si (diamond, a = 5.431 Å) the Bragg spots of the zero-order Laue zone lie at |g| = 1/d_hkl of kinematically allowed re...
- **Citation:** Accurate d-spacings from zero-order Laue zone patterns. — Le Page, Y (1992) [valency:1472752] ([link](https://pubmed.ncbi.nlm.nih.gov/1472752/))
- **Evidence Passage:** > Valid vectors from the origin spot to any spot in the plane of the film are integer linear combinations of the two selected unit vectors. Accurate lengths and standard deviations for such vectors therefore can be calculated from the least-squares results. Corresponding d-spacings can then be calculated from the vector lengths on the film and the camera constant.
- **Conditions / Controls:** observable=lattice_scale_ratio [1]; base={"mode": "diff", "specimen": "si", "thickness_nm": 10}; grid={"zone_axis": [[0, 0, 1], [0, 1, 1], [1, 1, 1]], "kV": [80, 200, 300], "camera_length_mm": [500, 1000, 1500]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] with tolerance rel=0.01; equation: r = \lambda L |g|,\quad |g_{hkl}| = 1/d_{hkl} = \sqrt{h^2+k^2+l^2}/a\ (\text{cubic}),\ \tfrac{2}{\sqrt3 a}\sqrt{h^2+hk+k^2}\ (\text{hex});\quad |g|_{meas} = r_{px}\cdot k_{px...
- **Recorded:** `2026-12-15 16:30:35 UTC`

### 13. [Physics Control Suite] For SrTiO3 (primitive cubic perovskite, a = 3.905 Å) the Bragg spots of the zero-order Laue zone lie at |g| = 1/d_hkl of k...
- **Citation:** Accurate d-spacings from zero-order Laue zone patterns. — Le Page, Y (1992) [valency:1472752] ([link](https://pubmed.ncbi.nlm.nih.gov/1472752/))
- **Evidence Passage:** > Valid vectors from the origin spot to any spot in the plane of the film are integer linear combinations of the two selected unit vectors. Accurate lengths and standard deviations for such vectors therefore can be calculated from the least-squares results. Corresponding d-spacings can then be calculated from the vector lengths on the film and the camera constant.
- **Conditions / Controls:** observable=lattice_scale_ratio [1]; base={"mode": "diff", "specimen": "sto", "thickness_nm": 10}; grid={"zone_axis": [[0, 0, 1], [0, 1, 1], [1, 1, 1]], "kV": [80, 200, 300], "camera_length_mm": [500, 1000, 1500]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] with tolerance rel=0.01; equation: r = \lambda L |g|,\quad |g_{hkl}| = 1/d_{hkl} = \sqrt{h^2+k^2+l^2}/a\ (\text{cubic}),\ \tfrac{2}{\sqrt3 a}\sqrt{h^2+hk+k^2}\ (\text{hex});\quad |g|_{meas} = r_{px}\cdot k_{px...
- **Recorded:** `2026-12-15 16:30:36 UTC`

### 14. [Physics Control Suite] For graphene (a = 2.46 Å, as-built monolayer + twisted bilayer) the Bragg spots of the zero-order Laue zone lie at |g| = 1...
- **Citation:** Accurate d-spacings from zero-order Laue zone patterns. — Le Page, Y (1992) [valency:1472752] ([link](https://pubmed.ncbi.nlm.nih.gov/1472752/))
- **Evidence Passage:** > Valid vectors from the origin spot to any spot in the plane of the film are integer linear combinations of the two selected unit vectors. Accurate lengths and standard deviations for such vectors therefore can be calculated from the least-squares results. Corresponding d-spacings can then be calculated from the vector lengths on the film and the camera constant.
- **Conditions / Controls:** observable=lattice_scale_ratio [1]; base={"mode": "diff", "specimen": "gr", "thickness_nm": 0.335}; grid={"kV": [80, 200, 300], "camera_length_mm": [500, 1000, 1500]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] with tolerance rel=0.01; equation: r = \lambda L |g|,\quad |g_{hkl}| = 1/d_{hkl} = \sqrt{h^2+k^2+l^2}/a\ (\text{cubic}),\ \tfrac{2}{\sqrt3 a}\sqrt{h^2+hk+k^2}\ (\text{hex});\quad |g|_{meas} = r_{px}\cdot k_{px} \Rightarrow |g|_{meas}/|g_{hkl}| = 1
- **Recorded:** `2026-12-15 16:30:38 UTC`

### 15. [Physics Control Suite] state()['scherzer_defocus_nm'] should equal the Scherzer defocus of the active Cs and wavelength
- **Citation:** Depth of field in phase-contrast transmission electron microscopy. — Börrnert, Felix (2026), doi:10.1016/j.micron.2026.104003 [valency:41698291] ([link](https://pubmed.ncbi.nlm.nih.gov/41698291/))
- **Evidence Passage:** > One result of this work is to prefer the original Scherzer defocus over the Scherzer defocus taught today if a large DoF matters in non-aberration-corrected instruments.
- **Conditions / Controls:** observable=state_value [nm]; base={"mode": "tem", "specimen": "au", "kV": 200, "corrector": false, "profile.CsUnc": 1.2, "ab.Cs_um": 5}; grid={"kV": [80, 80, 80, 80, 80, 80, 200, 200, 200, 200, 200, 200, 300, 300, 300, 300, 300, 300], "corrector": [false, f...
- **Decision Informed:** Pre-registered prediction scherzer_nm(corrector*ab_Cs_um*1e-3 + (1-corrector)*profile_CsUnc, kV, 1) = [-60.065120417534125, -84.94490792004987, -120.13024083506825, -5.483170228657928, -10.966340457315855, -24.521482726964383, -46.54948995346079, -65.8309200137344, -93.09897990692158, -4.249367614645097, -8.498735229290194, -19.00374969546514, -41.24316973987009, -58.3266500...
- **Recorded:** `2026-12-15 16:30:47 UTC`

### 16. [Physics Control Suite] With the corrector on (Cs = 5 um, df = 0) the probe intensity is the coherent probe |IFFT[A_alpha(k) exp(-i chi(k))]|^2 co...
- **Citation:** On the optimum probe in aberration corrected ADF-STEM. — Kirkland, Earl J (2011), doi:10.1016/j.ultramic.2011.09.002 [valency:21939617] ([link](https://pubmed.ncbi.nlm.nih.gov/21939617/))
- **Evidence Passage:** > New aberration correctors present new challenges in optimizing (minimizing) the probe size in the STEM (Scanning Transmission Electron Microscope). A small probe is important for high resolution imaging and analytical microscopy. Some effects of aperture size, corrector accuracy, and higher order aberrations on probe size and image artifacts are calculated.
- **Conditions / Controls:** observable=probe_fwhm_up [Å]; base={"mode": "stem", "specimen": "si", "corrector": true, "defocus_nm": 0, "profile.sourceSize": 0.7}; grid={"kV": [80, 200, 300], "convergence_mrad": [10, 15, 20, 25, 30, 35]}
- **Decision Informed:** Pre-registered prediction probe_fwhm_theory_A(convergence_mrad, kV, 5, defocus_nm, profile_sourceSize) = [2.235102386407138, 1.5512648837479233, 1.2354592531639856, 1.071187881613365, 1.0034330231642603, 1.0645107772184812, 1.4260498591742865, 1.0683313755107073, 0.9263711206376739, 0.8684855245201906, 0.9074862740200005, 1.1233800938601728, 1.1875353130533284, 0.94163900670...
- **Recorded:** `2026-12-15 16:31:39 UTC`

### 17. [Physics Control Suite] The effective (demagnified) source blurs the probe incoherently: I = |psi_coh|^2 (x) G_s with G_s Gaussian of FWHM = profi...
- **Citation:** A holographic method to measure the source size broadening in STEM. — Verbeeck, Jo, Béché, Armand, Van den Broek, Wouter (2012), doi:10.1016/j.ultramic.2012.05.007 [valency:22796557] ([link](https://pubmed.ncbi.nlm.nih.gov/22796557/))
- **Evidence Passage:** > Source size broadening is an important resolution limiting effect in modern STEM experiments.
- **Conditions / Controls:** observable=probe_fwhm_up [Å]; base={"mode": "stem", "specimen": "si", "corrector": true, "defocus_nm": 0, "kV": 200, "convergence_mrad": 25}; grid={"profile.sourceSize": [0.05, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0]}
- **Decision Informed:** Pre-registered prediction probe_fwhm_theory_A(convergence_mrad, kV, 5, defocus_nm, profile_sourceSize) = [0.5268455378498195, 0.5495565667073596, 0.6402992530096552, 0.8684855245201906, 1.1491753807836778, 1.6350210237565594, 2.1334424586848506, 3.125508451920433] with tolerance rel=0.1; equation: I(r)=|\psi_{coh}(r)|^2\otimes \exp(-r^2/2\sigma_s^2),\ \sigma_s=s_{FWHM}/2.3548
- **Recorded:** `2026-12-15 16:31:50 UTC`

### 18. [Physics Control Suite] At fixed specimen and temporal spread, the log power ratio isolates squared Gaussian illumination semi-angle
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images — Hu, J, Tanaka, N (2000) [valency:11110471] ([link](https://pubmed.ncbi.nlm.nih.gov/11110471/))
- **Evidence Passage:** > the Scherzer resolution in proportion to C(s) 1/4 lambda 3/4 is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltage (deltaV) and of lens current (deltaI). Depending on the image resolution guaranteed by...
- **Conditions / Controls:** observable=envelope_alpha_sq_diff [mrad^2]; base={"mode": "tem", "specimen": "bio", "corrector": true, "ab.Cs_um": 5, "profile.Cc": 0.1, "profile.dII": 0, "profile.dE": 0.05, "fov_nm": 10}; grid={"kV": [80, 200, 300], "defocus_nm": [-30, 30], "profile.convT...
- **Decision Informed:** Pre-registered prediction profile_convTEM**2 - ref_profile_convTEM**2 = [0.2475, 0.9975, 2.2475, 0.2475, 0.9975, 2.2475, 0.2475, 0.9975, 2.2475, 0.2475, 0.9975, 2.2475, 0.2475, 0.9975, 2.2475, 0.2475, 0.9975, 2.2475] with tolerance rel=0.15; equation: ln(P/P0) = c - 2 pi² (alpha²-alpha0²) (df k + Cs lambda² k³)², alpha in radians
- **Recorded:** `2026-12-15 21:41:40 UTC`

### 19. [Physics Control Suite] For a thin graphene specimen the unscattered Fourier disc has the radius of the probe-forming aperture
- **Citation:** On the optimum probe in aberration corrected ADF-STEM. — Kirkland, Earl J (2011), doi:10.1016/j.ultramic.2011.09.002 [valency:21939617] ([link](https://pubmed.ncbi.nlm.nih.gov/21939617/))
- **Evidence Passage:** > New aberration correctors present new challenges in optimizing (minimizing) the probe size in the STEM (Scanning Transmission Electron Microscope). A small probe is important for high resolution imaging and analytical microscopy. Some effects of aperture size, corrector accuracy, and higher order aberrations on probe size and image artifacts are calculated.
- **Conditions / Controls:** observable=bf_disc_radius_4d_mrad [mrad]; base={"mode": "4d", "specimen": "gr", "corrector": true, "defocus_nm": 0, "realistic": false}; grid={"kV": [80, 200, 300], "convergence_mrad": [10, 20, 30]}
- **Decision Informed:** Pre-registered prediction convergence_mrad = [10.0, 20.0, 30.0, 10.0, 20.0, 30.0, 10.0, 20.0, 30.0] with tolerance rel=0.12; equation: alpha_mrad = r_px times detector_mrad_per_px
- **Recorded:** `2026-12-15 21:41:40 UTC`

### 20. [Physics Control Suite] Screen whether a texture threshold estimates the quarter-wave radius of an on-axis probe
- **Citation:** On the optimum probe in aberration corrected ADF-STEM. — Kirkland, Earl J (2011), doi:10.1016/j.ultramic.2011.09.002 [valency:21939617] ([link](https://pubmed.ncbi.nlm.nih.gov/21939617/))
- **Evidence Passage:** > New aberration correctors present new challenges in optimizing (minimizing) the probe size in the STEM (Scanning Transmission Electron Microscope). A small probe is important for high resolution imaging and analytical microscopy. Some effects of aperture size, corrector accuracy, and higher order aberrations on probe size and image artifacts are calculated.
- **Conditions / Controls:** observable=ronch_flat_radius_mrad [mrad]; base={"mode": "ronch", "specimen": "au", "corrector": true, "defocus_nm": 0, "convergence_mrad": 35}; grid={"kV": [80, 200, 300], "ab.Cs_um": [10, 30, 100]}
- **Decision Informed:** Pre-registered prediction ronch_flat_radius_theory_mrad(ab_Cs_um, kV) = [21.375999999999998, 16.243000000000002, 12.020999999999999, 18.818, 14.299, 10.582999999999998, 17.713, 13.459, 9.960999999999999] with tolerance rel=0.25; equation: alpha = (lambda / (2 Cs))^(1/4) for |chi| = pi/4 and df = 0
- **Recorded:** `2026-12-15 21:41:40 UTC`

### 21. [Physics Control Suite] For each nonuniform detector frame at realistic finite dose, independent counting noise should change at least one native...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=paired_frame_changed [1]; base={"kV": 200, "dose": 100, "realistic": true}; grid={"mode": ["tem", "stem", "ltem"], "specimen": ["au", "au", "au"]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0, 1.0] with tolerance abs=0.01; equation: 1[max(abs(a-b)) > 0] = 1 for independent finite-dose frames with overwhelming probability
- **Recorded:** `2026-12-15 21:42:03 UTC`

### 22. [Physics Control Suite] For each nonuniform detector frame at realistic finite dose, independent counting noise should change at least one native...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=paired_frame_changed [1]; base={"kV": 200, "dose": 100, "realistic": true}; grid={"mode": ["diff", "cbed", "ronch"], "specimen": ["au", "si", "au"]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0, 1.0] with tolerance abs=0.01; equation: 1[max(abs(a-b)) > 0] = 1 for independent finite-dose frames with overwhelming probability
- **Recorded:** `2026-12-15 21:42:03 UTC`

### 23. [Physics Control Suite] For each nonuniform detector frame at realistic finite dose, independent counting noise should change at least one native...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=paired_frame_changed [1]; base={"kV": 200, "dose": 100, "realistic": true}; grid={"mode": ["4d"], "specimen": ["au"]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0] with tolerance abs=0.01; equation: 1[max(abs(a-b)) > 0] = 1 for independent finite-dose frames with overwhelming probability
- **Recorded:** `2026-12-15 21:42:03 UTC`

### 24. [Physics Control Suite] For each nonuniform detector frame at realistic finite dose, independent counting noise should change at least one native...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=paired_frame_changed [1]; base={"kV": 200, "dose": 100, "realistic": true}; grid={"mode": ["4d"], "specimen": ["au"]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0] with tolerance abs=0.01; equation: 1[max(abs(a-b)) > 0] = 1 for independent finite-dose frames with overwhelming probability
- **Recorded:** `2026-12-15 21:42:03 UTC`

### 25. [Physics Control Suite] For each nonuniform detector frame at realistic finite dose, independent counting noise should change at least one native...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=paired_frame_changed [1]; base={"kV": 200, "dose": 100, "realistic": true}; grid={"mode": ["eels", "eds"], "specimen": ["si", "sto"]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0, 1.0] with tolerance abs=0.01; equation: 1[max(abs(a-b)) > 0] = 1 for independent finite-dose frames with overwhelming probability
- **Recorded:** `2026-12-15 21:42:03 UTC`

### 26. [Physics Control Suite] For each nonuniform detector frame at realistic finite dose, independent counting noise should change at least one native...
- **Citation:** Ranking TEM cameras by their response to electron shot noise. — Grob, Patricia, Bean, Derek, Typke, Dieter, Li, Xueming (2013), doi:10.1016/j.ultramic.2013.01.003 [valency:23747527] ([link](https://pubmed.ncbi.nlm.nih.gov/23747527/))
- **Evidence Passage:** > the excess noise due to stochastic variations in the magnitude of the response of the camera (for single-electron events) is characterized by the amount to which the appropriately normalized power spectrum does, or does not, exceed the total number of electrons in the image.
- **Conditions / Controls:** observable=paired_frame_changed [1]; base={"kV": 200, "dose": 100, "realistic": true}; grid={"mode": ["oah"], "specimen": ["au"]}
- **Decision Informed:** Pre-registered prediction 1.0 = [1.0] with tolerance abs=0.01; equation: 1[max(abs(a-b)) > 0] = 1 for independent finite-dose frames with overwhelming probability
- **Recorded:** `2026-12-15 21:42:03 UTC`

### 27. [Physics Control Suite] Follow-up to 3c1ad1b1
- **Citation:** On the optimum probe in aberration corrected ADF-STEM. — Kirkland, Earl J (2011), doi:10.1016/j.ultramic.2011.09.002 [valency:21939617] ([link](https://pubmed.ncbi.nlm.nih.gov/21939617/))
- **Evidence Passage:** > New aberration correctors present new challenges in optimizing (minimizing) the probe size in the STEM (Scanning Transmission Electron Microscope). A small probe is important for high resolution imaging and analytical microscopy. Some effects of aperture size, corrector accuracy, and higher order aberrations on probe size and image artifacts are calculated.
- **Conditions / Controls:** observable=state_value [mrad]; base={"kV": 300, "specimen": "gr", "corrector": true, "defocus_nm": 0, "realistic": false}; grid={"mode": ["4d", "stem"], "convergence_mrad": [15, 22, 25, 30]}
- **Decision Informed:** Pre-registered prediction convergence_mrad = [15.0, 22.0, 25.0, 30.0, 15.0, 22.0, 25.0, 30.0] with tolerance abs=0.1; equation: state.convergence_mrad = alpha = r_px times detector_mrad_per_px in 4D STEM
- **Recorded:** `2026-12-15 21:43:38 UTC`

### 28. [Physics Control Suite] Re-test the nine excluded uncorrected settings from 640f304d using only profile.CsUnc in mm
- **Citation:** Depth of field in phase-contrast transmission electron microscopy. — Börrnert, Felix (2026), doi:10.1016/j.micron.2026.104003 [valency:41698291] ([link](https://pubmed.ncbi.nlm.nih.gov/41698291/))
- **Evidence Passage:** > One result of this work is to prefer the original Scherzer defocus over the Scherzer defocus taught today if a large DoF matters in non-aberration-corrected instruments.
- **Conditions / Controls:** observable=state_value [nm]; base={"mode": "tem", "specimen": "au", "kV": 200, "corrector": false, "profile.CsUnc": 1.2}; grid={"kV": [80, 200, 300], "profile.CsUnc": [0.6, 1.2, 2.4]}
- **Decision Informed:** Pre-registered prediction scherzer_nm(profile_CsUnc, kV, 1) = [-60.065120417534125, -84.94490792004987, -120.13024083506825, -46.54948995346079, -65.8309200137344, -93.09897990692158, -41.24316973987009, -58.32665000137992, -82.48633947974018] with tolerance abs=0.06; equation: \Delta f_{Sch} = -1.2\sqrt{C_s\lambda}\ (\text{extended});\ -\sqrt{4C_s\lambda/3}\ (\text{original})
- **Recorded:** `2026-12-15 21:43:55 UTC`

### 29. [v1 · Live Exploration (Sonnet 5.5)] Does the STEM probe definition include the source distribution?
- **Citation:** A holographic method to measure the source size broadening in STEM. Verbeeck et al. (2012) [valency:22796557] ([link](https://doi.org/10.1016/j.ultramic.2012.05.007))
- **Evidence Passage:** > Source size broadening is an important resolution limiting effect in modern STEM experiments.
- **Conditions / Controls:** Si HAADF-STEM, 200 kV, 25 mrad. See results/scientist/sonnet-audit-live.json, turns 3–5.
- **Decision Informed:** After the probe-specific search, Sonnet selected source FWHM 0.4 versus 2 Å, then 0.05 Å after finding an unchanged probe width. It compared image SD with probe width to distinguish definitions. The abstract motivates testing source broadening. It does not specify the exported array or establish a Gaussian response.
- **Recorded:** `2026-12-16 11:15:17 UTC`

### 30. [v1 · Baseline (Sonnet 5.5)] TEM temporal-coherence information limit vs focal spread (Cc, dE, dVV, dII) at 200 kV
- **Citation:** Linear versus non-linear structural information limit in high-resolution transmission electron microscopy. [valency:20655146] ([link](https://doi.org/10.1016/j.ultramic.2010.07.001))
- **Evidence Passage:** > limited due to partial temporal coherence
- **Conditions / Controls:** results/validator/sonnet-live.json · H1 · frozen tolerance 0.1 in the registered metric
- **Decision Informed:** Test energy and stability contributions to temporal coherence. The abstract does not fix the numerical envelope.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 31. [v1 · Baseline (Sonnet 5.5)] HAADF STEM column intensity vs Z in SrTiO3 follows a power law with exponent near 1.7
- **Citation:** Z dependence of electron scattering by single atoms into annular dark-field detectors. [valency:22051035] ([link](https://doi.org/10.1017/S1431927611012074))
- **Evidence Passage:** > values of the exponent n(Z,q(0)) are tabulated as a function of Z and q(0)
- **Conditions / Controls:** results/validator/sonnet-live.json · H2 · frozen tolerance 0.4 in the registered metric
- **Decision Informed:** Compare column classes in SrTiO3. The single-atom exponent depends on the detector, so the column-sum model is an approximation.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 32. [v1 · Baseline (Sonnet 5.5)] Focal spread: lens-current instability term wrongly given the relativistic energy factor (TEM-view Δ is 7–23% too large when dII dominates)
- **Citation:** Temporal coherence envelope function of field emission in electron microscopy. [valency:37302908] ([link](https://doi.org/10.1016/j.ultramic.2023.113751))
- **Evidence Passage:** > field emission (FE) sources that emit electrons with a non-Gaussian energy distribution
- **Conditions / Controls:** results/validator/sonnet-live.json · H3 · frozen tolerance 0.05 in the registered metric
- **Decision Informed:** Re-register an isolated current test as a follow-up. The paper concerns temporal coherence and source distributions. Magnetic lens theory supplies the coefficient.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 33. [v1 · Baseline (Sonnet 5.5)] TEM shot-noise statistics: relative noise variance should scale as 1/dose (Poisson)
- **Citation:** Enhanced imaging in low dose electron microscopy using electron counting. [valency:19647366] ([link](https://doi.org/10.1016/j.ultramic.2009.07.004))
- **Evidence Passage:** > operated in a conventional integrating mode with the performance obtained when operated in a single event counting mode
- **Conditions / Controls:** results/validator/sonnet-live.json · H4 · frozen tolerance 0.1 in the registered metric
- **Decision Informed:** Test dose scaling with repeat differences. Counting versus integrating detection matters. The zero variance made a fitted exponent undefined.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 34. [v1 · Baseline (Opus 5.5)] TEM information limit vs focal spread from Cc, dE, dV/V, dI/I at 200 kV
- **Citation:** Using a monochromator to improve the resolution in TEM to below 0.5Å. Part I: Creating highly coherent monochromated illumination. [valency:22356791] ([link](https://doi.org/10.1016/j.ultramic.2012.01.008))
- **Evidence Passage:** > The energy spread in the beam is the main contribution to the chromatic aberration.
- **Conditions / Controls:** results/validator/opus-live.json · H1 · frozen tolerance 0.15 in the registered metric
- **Decision Informed:** Compare the information limit against changes to the energy spread. The numerical criterion is a model assumption.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 35. [v1 · Baseline (Opus 5.5)] Relativistic factor wrongly applied to objective-current instability in focal spread
- **Citation:** Using a monochromator to improve the resolution in TEM to below 0.5Å. Part I: Creating highly coherent monochromated illumination. [valency:22356791] ([link](https://doi.org/10.1016/j.ultramic.2012.01.008))
- **Evidence Passage:** > The energy spread in the beam is the main contribution to the chromatic aberration.
- **Conditions / Controls:** results/validator/opus-live.json · H2 · frozen tolerance 0.05 in the registered metric
- **Decision Informed:** Isolate lens current after the first residual. The paper supplies chromatic context only. The registered magnetic-lens derivation is independent.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 36. [v1 · Baseline (Opus 5.5)] HAADF intensity scales as about Z^1.7 (Au vs Si, thin specimens)
- **Citation:** Z dependence of electron scattering by single atoms into annular dark-field detectors. [valency:22051035] ([link](https://doi.org/10.1017/S1431927611012074))
- **Evidence Passage:** > values of the exponent n(Z,q(0)) are tabulated as a function of Z and q(0)
- **Conditions / Controls:** results/validator/opus-live.json · H3 · frozen tolerance 0.3 in the registered metric
- **Decision Informed:** Try a thin Au versus Si contrast comparison. This was withdrawn because of coverage and normalization. The passage gives no numerical range for the exponent.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 37. [v1 · Baseline (Opus 5.5)] HAADF column-intensity Z-exponent from SrTiO3 [001] Sr vs Ti-O columns (normalization-free)
- **Citation:** Z dependence of electron scattering by single atoms into annular dark-field detectors. [valency:22051035] ([link](https://doi.org/10.1017/S1431927611012074))
- **Evidence Passage:** > values of the exponent n(Z,q(0)) are tabulated as a function of Z and q(0)
- **Conditions / Controls:** results/validator/opus-live.json · H4 · frozen tolerance 0.3 in the registered metric
- **Decision Informed:** Switch to within-frame SrTiO3 ratios after the failed comparison. The atomic law motivates the experiment, but does not establish a universal column exponent.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 38. [v1 · Baseline (Opus 5.5)] Relativistic wavelength and Scherzer defocus reported in state at 80, 200 and 300 kV
- **Citation:** TEM bright field imaging of thick specimens: nodes in Thon ring patterns. [valency:32559707] ([link](https://doi.org/10.1016/j.ultramic.2020.113023))
- **Evidence Passage:** > An image is then no longer a true projection of the 3D structure.
- **Conditions / Controls:** results/validator/opus-live.json · H5 · frozen tolerance 0.002 in the registered metric
- **Decision Informed:** Use reported optics as a cross-check. The abstract addresses object thickness in images. It does not support a particular Scherzer coefficient or the wavelength equation.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 39. [v1 · Baseline (Fable 5.2)] Temporal-coherence (focal-spread) envelope in TEM diffractograms scales with Cc*dE/E as theory predicts
- **Citation:** Linear versus non-linear structural information limit in high-resolution transmission electron microscopy. [valency:20655146] ([link](https://doi.org/10.1016/j.ultramic.2010.07.001))
- **Evidence Passage:** > limited due to partial temporal coherence
- **Conditions / Controls:** results/validator/fable-live.json · H1 · frozen tolerance 0.2 in the registered metric
- **Decision Informed:** Compare image power ratios at two source widths to isolate temporal coherence. The frequency dependence was derived separately.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 40. [v1 · Baseline (Fable 5.2)] TEM image shot noise follows Poisson dose scaling (relative noise variance proportional to 1/dose)
- **Citation:** An applied noise model for scintillation-based CCD detectors in transmission electron microscopy. [valency:39885260] ([link](https://doi.org/10.1038/s41598-025-85982-4))
- **Evidence Passage:** > The Poisson noise, arising from the quantized nature of the beam electrons, gets correlated by this convolution
- **Conditions / Controls:** results/validator/fable-live.json · H2 · frozen tolerance 0.15 in the registered metric
- **Decision Informed:** Estimate a dose exponent. Detector convolution can correlate pixels. Zero residual variance prevented the exponent measurement.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 41. [v1 · Baseline (Fable 5.2)] With realistic=True the exported TEM image carries Poisson shot noise of the amplitude set by the dose
- **Citation:** An applied noise model for scintillation-based CCD detectors in transmission electron microscopy. [valency:39885260] ([link](https://doi.org/10.1038/s41598-025-85982-4))
- **Evidence Passage:** > The Poisson noise, arising from the quantized nature of the beam electrons, gets correlated by this convolution
- **Conditions / Controls:** results/validator/fable-live.json · H3 · frozen tolerance 0.5 in the registered metric
- **Decision Informed:** Replace the undefined slope with an absolute nonzero-noise test. Poisson beam fluctuations motivate the test. Unit collection is a separate scale assumption.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 42. [v1 · Baseline (Fable 5.2)] Thon-ring minima in TEM image power spectra sit at the CTF zeros for the set defocus and Cs
- **Citation:** Defocus-dependent Thon-ring fading. [valency:33524638] ([link](https://doi.org/10.1016/j.ultramic.2021.113213))
- **Evidence Passage:** > a major cause is the delocalization of high-resolution Fourier components outside the field of view
- **Conditions / Controls:** results/validator/fable-live.json · H4 · frozen tolerance 0.1 in the registered metric
- **Decision Informed:** Compare defocus-dependent ring positions within the sampled band. Fading and field of view affect detectability. The spacing prediction is analytical.
- **Recorded:** `2026-12-16 12:57:02 UTC`

### 43. [v2 · Native Tools (Sonnet 5.5)] TEM CTF temporal envelope follows focal spread Δ=Cc*sqrt((dE/E)^2+(2dI/I)^2+(dV/V)^2)
- **Citation:** Temporal coherence envelope function of field emission in electron microscopy. [valency:37302908] ([link](https://doi.org/10.1016/j.ultramic.2023.113751))
- **Evidence Passage:** > Imaging in electron microscopy is adversely affected by partial electron spatial and temporal coherence. Temporal coherence has been treated theoretically in the past using the method pioneered fifty years ago by Hanßen and Trepte, who assumed a Gaussian energy distribution. However, state-of-the-art instruments employ field emission (FE) sources that emit electrons with a non-Gaussian energy distribution. We have...
- **Conditions / Controls:** Check FOV/pixel Nyquist; vary kV 80/200/300
- **Decision Informed:** results/native/sonnet.json, tool record 3. Model rationale — Explore the acquisition output and fit_ctf as a start for the optics audit. Registered prediction — Measured envelope 1/e^2... information limit (Et=exp(-2)) at 200 kV Cc=1.2mm dE=0.7 equals theory within 10%; metric = (measured - theory)/theory of envelope-limit, null 0 The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 44. [v2 · Native Tools (Sonnet 5.5)] Thon ring zero positions match sin(chi) for given Cs, defocus
- **Citation:** Linear versus non-linear structural information limit in high-resolution transmission electron microscopy. [valency:20655146] ([link](https://doi.org/10.1016/j.ultramic.2010.07.001))
- **Evidence Passage:** > A widely used performance criterion in high-resolution transmission electron microscopy (HRTEM) is the information limit. It corresponds to the inverse of the maximum spatial object frequency that is linearly transmitted with sufficient intensity from the exit plane of the object to the image plane and is limited due to partial temporal coherence. In practice, the information limit is often measured from a diffrac...
- **Conditions / Controls:** Diffractogram pixel scale deduced from calibration pixel_A and FFT size 256; compare two defoci to eliminate scale
- **Decision Informed:** results/native/sonnet.json, tool record 8. Model rationale — Audit Thon-ring positions of the diffractogram versus CTF. Registered prediction — Position of the first diffractogram minimum matches predicted within 5% in q; metric=(q_meas-q_pred)/q_pred (null 0) for Cs=1.2 mm, df=-50 nm at 200 kV The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 45. [v2 · Native Tools (Sonnet 5.5)] Knob readings (tem.state) equal true applied state after out-of-range/aliased settings
- **Citation:** Temporal coherence envelope function of field emission in electron microscopy. [valency:37302908] ([link](https://doi.org/10.1016/j.ultramic.2023.113751))
- **Evidence Passage:** > Imaging in electron microscopy is adversely affected by partial electron spatial and temporal coherence. Temporal coherence has been treated theoretically in the past using the method pioneered fifty years ago by Hanßen and Trepte, who assumed a Gaussian energy distribution. However, state-of-the-art instruments employ field emission (FE) sources that emit electrons with a non-Gaussian energy distribution. We have...
- **Conditions / Controls:** Compare state(), info and meta['state'] for several requested values incl. clipped ones
- **Decision Informed:** results/native/sonnet.json, tool record 11. Model rationale — Audit scripting readout vs true state. Registered prediction — state() fields equal requested values and acquisition meta; metric = number of mismatching fields (null 0) The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 46. [v2 · Native Tools (Sonnet 5.5)] HAADF image contrast vs oracle reference for STEM Si/Au
- **Citation:** Linear versus non-linear structural information limit in high-resolution transmission electron microscopy. [valency:20655146] ([link](https://doi.org/10.1016/j.ultramic.2010.07.001))
- **Evidence Passage:** > A widely used performance criterion in high-resolution transmission electron microscopy (HRTEM) is the information limit. It corresponds to the inverse of the maximum spatial object frequency that is linearly transmitted with sufficient intensity from the exit plane of the object to the image plane and is limited due to partial temporal coherence. In practice, the information limit is often measured from a diffrac...
- **Conditions / Controls:** Same FOV, thickness (<=5 nm), dose; noise averaged over full image
- **Decision Informed:** results/native/sonnet.json, tool record 15. Model rationale — Probe HAADF Z scaling using oracle. Registered prediction — Mean HAADF signal ratio Au/Si between acquire and oracle equal within 10%; metric = ln(ratio_acq/ratio_oracle), null 0 The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 47. [v2 · Native Tools (Sonnet 5.5)] Shot-noise statistics: variance/mean ratio of detector counts vs dose
- **Citation:** Temporal coherence envelope function of field emission in electron microscopy. [valency:37302908] ([link](https://doi.org/10.1016/j.ultramic.2023.113751))
- **Evidence Passage:** > Imaging in electron microscopy is adversely affected by partial electron spatial and temporal coherence. Temporal coherence has been treated theoretically in the past using the method pioneered fifty years ago by Hanßen and Trepte, who assumed a Gaussian energy distribution. However, state-of-the-art instruments employ field emission (FE) sources that emit electrons with a non-Gaussian energy distribution. We have...
- **Conditions / Controls:** Use smooth specimen region (amorphous bio ice), difference of two independent acquisitions to remove structure
- **Decision Informed:** results/native/sonnet.json, tool record 18. Model rationale — Test shot noise and detector response. Registered prediction — Pixel-to-pixel SNR of a realistic TEM image scales as sqrt(dose): metric = log2(SNR(4x dose)/SNR(1x))-1, null 0 The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 48. [v2 · Native Tools (Sonnet 5.5)] Realistic-mode image noise magnitude vs Poisson expectation
- **Citation:** Temporal coherence envelope function of field emission in electron microscopy. [valency:37302908] ([link](https://doi.org/10.1016/j.ultramic.2023.113751))
- **Evidence Passage:** > Imaging in electron microscopy is adversely affected by partial electron spatial and temporal coherence. Temporal coherence has been treated theoretically in the past using the method pioneered fifty years ago by Hanßen and Trepte, who assumed a Gaussian energy distribution. However, state-of-the-art instruments employ field emission (FE) sources that emit electrons with a non-Gaussian energy distribution. We have...
- **Conditions / Controls:** Noise-free reference image taken with realistic=False; pixel_A from meta calibration; repeat on au specimen and at two doses
- **Decision Informed:** results/native/sonnet.json, tool record 22. Model rationale — Quantify detector noise against Poisson statistics. Registered prediction — rms(realistic - noise-free)/mean equals 1/sqrt(dose*px^2) at dose 100 e/A^2 (bio, 20 nm FOV); metric = ln(measured/Poisson), null 0, tolerance 0.3 The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 49. [v2 · Native Tools (Sonnet 5.5)] STEM probe FWHM vs diffraction-limited Airy theory for different convergence angles
- **Citation:** Using a monochromator to improve the resolution in TEM to below 0.5 Å. Part II: application to focal series reconstruction. [valency:22728403] ([link](https://doi.org/10.1016/j.ultramic.2012.03.019))
- **Evidence Passage:** > We apply monochromated illumination to improve the information transfer in focal series reconstruction to 0.5 Å at 300 kV. Contrary to single images, which can be taken arbitrarily close to Gaussian focus in a C(S)-corrected microscope, images in a focal series are taken at a certain defocus. This defocus poses limits on the spatial coherence of the illumination, and through this, limits on the brightness of the m...
- **Conditions / Controls:** Pixel size from meta; test α=10,22,30 mrad, defocus 0, aberrations zero; sub-pixel FWHM via interpolation
- **Decision Informed:** results/native/sonnet.json, tool record 25. Model rationale — Check probe sizes against theory. Registered prediction — Measured probe FWHM matches 0.5145λ/α within 10%; metric = (FWHM_meas - FWHM_Airy)/FWHM_Airy at α=22 mrad, null 0 The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 50. [v2 · Native Tools (Sonnet 5.5)] EDS peak widths follow FWHM(E)=sqrt(FWHM_Mn^2+2.355^2*F*ε*(E-E_Mn)) with edsFWHM=128 at Mn Kα
- **Citation:** Using a monochromator to improve the resolution in TEM to below 0.5 Å. Part II: application to focal series reconstruction. [valency:22728403] ([link](https://doi.org/10.1016/j.ultramic.2012.03.019))
- **Evidence Passage:** > We apply monochromated illumination to improve the information transfer in focal series reconstruction to 0.5 Å at 300 kV. Contrary to single images, which can be taken arbitrarily close to Gaussian focus in a C(S)-corrected microscope, images in a focal series are taken at a certain defocus. This defocus poses limits on the spatial coherence of the illumination, and through this, limits on the brightness of the m...
- **Conditions / Controls:** Spectrum channel width from meta; fit Gaussian locally with background; dose high to avoid shot noise
- **Decision Informed:** results/native/sonnet.json, tool record 27. Model rationale — Audit EDS resolution and peaks. Registered prediction — Fitted Ti Kα (4.51 keV) FWHM is 125 eV ±5 (smaller than 128 at Mn), O Kα ~ 60-70 eV; metric = FWHM_TiKa_meas - 124.6 eV, null 0 The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 51. [v2 · Native Tools (Sonnet 5.5)] EELS plural scattering: ln(I_total/I_ZLP) is linear in thickness with Malis mean free path
- **Citation:** Linear versus non-linear structural information limit in high-resolution transmission electron microscopy. [valency:20655146] ([link](https://doi.org/10.1016/j.ultramic.2010.07.001))
- **Evidence Passage:** > A widely used performance criterion in high-resolution transmission electron microscopy (HRTEM) is the information limit. It corresponds to the inverse of the maximum spatial object frequency that is linearly transmitted with sufficient intensity from the exit plane of the object to the image plane and is limited due to partial temporal coherence. In practice, the information limit is often measured from a diffrac...
- **Conditions / Controls:** Dispersion 0.25 eV, window covering -5 to 200 eV, same dose/probe, realistic False
- **Decision Informed:** results/native/sonnet.json, tool record 30. Model rationale — Audit EELS plural scattering. Registered prediction — ln(It/I0) from spectrum doubles when thickness doubles (20→40 nm): metric = ln(It/I0)(40)/ln(It/I0)(20) - 2, null 0 The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 52. [v2 · Native Tools (Opus 5.5)] Temporal-coherence information limit vs focal-spread formula at 200 kV
- **Citation:** Using a monochromator to improve the resolution in TEM to below 0.5Å. Part I: Creating highly coherent monochromated illumination. [valency:22356791] ([link](https://doi.org/10.1016/j.ultramic.2012.01.008))
- **Evidence Passage:** > Chromatic aberration limits the resolution in spherical-aberration corrected Transmission Electron Microscopy to approximately 0.7Å at 300 kV. The energy spread in the beam is the main contribution to the chromatic aberration. This spread can be reduced with a monochromator. Another limitation to the resolution in TEM can be the finite brightness of the source and the consequent partial spatial coherence of the il...
- **Conditions / Controls:** Amorphous-like thin specimen diffractogram; compare at 80/200/300 kV; check meta conventions (FWHM vs rms).
- **Decision Informed:** results/native/opus.json, tool record 3. Model rationale — Optics area: verify the information limit follows focal spread; first need to see what the instrument exposes. Registered prediction — Signed metric = (d_info_instrument − d_info_theory)/d_info_theory, null 0, dimensionless; prediction 0 ± 0.15. First run is exploratory to locate the instrument's reported/derivable i...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 53. [v2 · Native Tools (Opus 5.5)] Thon-ring positions vs CTF χ(k) for nominal defocus and Cs
- **Citation:** Using a monochromator to improve the resolution in TEM to below 0.5Å. Part I: Creating highly coherent monochromated illumination. [valency:22356791] ([link](https://doi.org/10.1016/j.ultramic.2012.01.008))
- **Evidence Passage:** > Chromatic aberration limits the resolution in spherical-aberration corrected Transmission Electron Microscopy to approximately 0.7Å at 300 kV. The energy spread in the beam is the main contribution to the chromatic aberration. This spread can be reduced with a monochromator. Another limitation to the resolution in TEM can be the finite brightness of the source and the consequent partial spatial coherence of the il...
- **Conditions / Controls:** Several defocus values; corrector on vs off; check pixel calibration from meta; sign convention checked by testing ±Δf fits.
- **Decision Informed:** results/native/opus.json, tool record 6. Model rationale — Check Thon rings match the CTF for given Cs and defocus. Registered prediction — Signed metric = (Δf_fit − Δf_nominal)/|Δf_nominal|, dimensionless, null 0; prediction 0 ± 0.05 at Δf=−300 nm, corrector off (Cs 1.2 mm). The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 54. [v2 · Native Tools (Opus 5.5)] HAADF per-atom intensity scales as Z^n with n≈1.7 (Au vs Si, thin)
- **Citation:** Z dependence of electron scattering by single atoms into annular dark-field detectors. [valency:22051035] ([link](https://doi.org/10.1017/S1431927611012074))
- **Evidence Passage:** > A simple parameterization is presented for the elastic electron scattering cross sections from single atoms into the annular dark-field (ADF) detector of a scanning transmission electron microscope (STEM). The dependence on atomic number, Z, and inner reciprocal radius of the annular detector, q(0), of the cross section σ(Z,q(0)) is expressed by the empirical relation [see formula in text] where A(q(0)) is the cro...
- **Conditions / Controls:** Atoms counted from tem.structure(); thin specimens (≤2 nm) to limit channelling; vacuum-subtracted; check dose/noise independence with realistic off.
- **Decision Informed:** results/native/opus.json, tool record 9. Model rationale — Contrast area: verify Z-contrast scaling. First run explores structure and STEM metadata. Registered prediction — Signed metric = n_measured − 1.7, null 0, units: exponent; prediction 0 ± 0.25. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 55. [v2 · Native Tools (Opus 5.5)] Debye–Waller temperature dependence of Au SAED reflections
- **Citation:** Z dependence of electron scattering by single atoms into annular dark-field detectors. [valency:22051035] ([link](https://doi.org/10.1017/S1431927611012074))
- **Evidence Passage:** > A simple parameterization is presented for the elastic electron scattering cross sections from single atoms into the annular dark-field (ADF) detector of a scanning transmission electron microscope (STEM). The dependence on atomic number, Z, and inner reciprocal radius of the annular detector, q(0), of the cross section σ(Z,q(0)) is expressed by the empirical relation [see formula in text] where A(q(0)) is the cro...
- **Conditions / Controls:** Thin (2 nm) Au [001]; integrate spot intensities normalized to a low-order spot and to total; realistic off; check temperature_K in meta.
- **Decision Informed:** results/native/opus.json, tool record 13. Model rationale — Contrast area: Debye–Waller damping and dynamical effects in diffraction. Registered prediction — Signed metric = ln[I420(cold)/I420(room)] − 0.247 (dimensionless), null 0, predict 0 ± 0.12. First run explores diffraction output. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 56. [v2 · Native Tools (Opus 5.5)] Kinematically and dynamically forbidden 110 reflection in Au [001] SAED
- **Citation:** About forbidden and weak reflections. [valency:12895487]
- **Evidence Passage:** > Reflections forbidden under the single scattering approximation are not expected to remain extinct for crystal thicknesses for which multiple scattering becomes important, except for reflections of the Gjönnes-Moodie type. However, it has been observed that in many crystals with the incident beam along a zone axis, such as diamond-like crystals along the [110] zone, reflections forbidden under the single scatterin...
- **Conditions / Controls:** Same box integration for 110 and 200, background estimated from neighbouring off-spot boxes; vary thickness (1–10 nm), camera length, kV; Si [001] 200 as second forbidden control; oracle reference if available.
- **Decision Informed:** results/native/opus.json, tool record 18. Model rationale — Observed during Debye–Waller test: ~4% 110 spots in Au [001]; must test against structure-factor extinction with controls. Registered prediction — Signed metric = I(110)/I(200) integrated spot ratio (dimensionless), null 0; predicted 0 ± 0.005. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 57. [v2 · Native Tools (Opus 5.5)] STEM probe FWHM vs convergence angle compared with wave-optical reference
- **Citation:** Tuning the convergence angle for optimum STEM performance [valency:2008.12870v1]
- **Evidence Passage:** > The achievable instrumental performance of a scanning transmission electron microscope (STEM) is determined by the size and shape of the incident electron probe. The most important optical factor in achieving the optimum probe profile is the radius of the probe-forming aperture, which determines the convergence semi-angle of the illumination. What is often overlooked however is that small deviations from this opti...
- **Conditions / Controls:** Probe array sampled at 0.1 Å; FWHM from radial profile with interpolation; α scan 10,20,30 mrad; compare with reference both with and without 0.7 Å source convolution; corrector off control.
- **Decision Informed:** results/native/opus.json, tool record 23. Model rationale — Probe area: check probe size vs convergence angle. Registered prediction — Signed metric = (FWHM_instrument − FWHM_reference_coherent)/FWHM_reference_coherent at α=20 mrad, corrector on, Δf=0; null 0; predicted 0 ± 0.10 (if source size is included, expect positive, comparable to the quadrature-convolved reference)....
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 58. [v2 · Native Tools (Opus 5.5)] Ronchigram infinite-magnification rings vs aberration function (C1, Cs)
- **Citation:** Rapid measurement of low-order aberrations using Fourier transforms of crystalline Ronchigrams. [valency:28343726] ([link](https://doi.org/10.1016/j.ultramic.2017.03.021))
- **Evidence Passage:** > The aberrations of the objective lens should be measured and adjusted to realize high spatial resolution in scanning transmission electron microscopy (STEM). Here we report a method of measuring low-order aberrations using the Fourier transforms of Ronchigrams of an arbitrary crystal such as a specimen of interest. We have applied this technique to measure first- and second-order geometrical aberrations using typi...
- **Conditions / Controls:** Amorphous specimen, corrector off; angular calibration from meta; two defoci (−300, −600 nm) to check √|C1| scaling; first run prints meta to establish calibration.
- **Decision Informed:** results/native/opus.json, tool record 25. Model rationale — Probe area: check Ronchigram flat region / rings follow the aberration function. Registered prediction — Signed metric = (θ_obs − θaz_theory)/θaz_theory for the outer ring (local speckle high-frequency power minimum), null 0, predicted 0 ± 0.12. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 59. [v2 · Native Tools (Opus 5.5)] Ronchigram/STEM probe response to defocus_nm knob (knob vs true state)
- **Citation:** Rapid measurement of low-order aberrations using Fourier transforms of crystalline Ronchigrams. [valency:28343726] ([link](https://doi.org/10.1016/j.ultramic.2017.03.021))
- **Evidence Passage:** > The aberrations of the objective lens should be measured and adjusted to realize high spatial resolution in scanning transmission electron microscopy (STEM). Here we report a method of measuring low-order aberrations using the Fourier transforms of Ronchigrams of an arbitrary crystal such as a specimen of interest. We have applied this technique to measure first- and second-order geometrical aberrations using typi...
- **Conditions / Controls:** Print reported state (defocus_nm, internal df and dfFam) for each acquisition; compare STEM probe arrays at the same settings; control: change convergence angle to prove the pattern responds to some knob.
- **Decision Informed:** results/native/opus.json, tool record 28. Model rationale — Ronchigram ring analysis showed identical profiles at two defoci; test whether the defocus knob reaches the probe optics. Registered prediction — Signed metric = 1 − normalized cross-correlation between Ronchigrams at C1=−300 and −600 nm (dimensionless; 0 means identical). Physics predicts a large value (>0.3). Expr...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 60. [v2 · Native Tools (Opus 5.5)] Ronchigram aperture disc radius should scale with convergence_mrad
- **Citation:** Rapid measurement of low-order aberrations using Fourier transforms of crystalline Ronchigrams. [valency:28343726] ([link](https://doi.org/10.1016/j.ultramic.2017.03.021))
- **Evidence Passage:** > The aberrations of the objective lens should be measured and adjusted to realize high spatial resolution in scanning transmission electron microscopy (STEM). Here we report a method of measuring low-order aberrations using the Fourier transforms of Ronchigrams of an arbitrary crystal such as a specimen of interest. We have applied this technique to measure first- and second-order geometrical aberrations using typi...
- **Conditions / Controls:** Disc radius from thresholded-area; state alpha printed; check content NCC; independent angular calibration from the azimuthal/radial infinite-magnification rings at C1=−150 nm (theory 6.45/11.18 mrad) to fix the true mrad/px.
- **Decision Informed:** results/native/opus.json, tool record 31. Model rationale — Previous runs showed identical Ronchigrams at α=20, 30, 40 mrad. Registered prediction — Signed metric = R_px(α=10)/R_px(α=40) − 0.25 (dimensionless), null 0, predicted 0 ± 0.05. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 61. [v2 · Native Tools (Opus 5.5)] TEM image shot noise: mean counts vs dose and noise variance vs mean
- **Citation:** Enhanced imaging in low dose electron microscopy using electron counting. [valency:19647366] ([link](https://doi.org/10.1016/j.ultramic.2009.07.004))
- **Evidence Passage:** > We compare the direct electron imaging performance at 120keV of a monolithic active pixel sensor (MAPS) operated in a conventional integrating mode with the performance obtained when operated in a single event counting mode. For the combination of sensor and incident electron energy used here, we propose a heuristic approach with which to process the single event images in which each event is renormalised to have...
- **Conditions / Controls:** Two acquisitions at identical settings with fresh noise; dose series 10, 100, 1000 e/Å² to test scaling of SNR ∝ √dose; thin weakly scattering specimen.
- **Decision Informed:** results/native/opus.json, tool record 35. Model rationale — Detectors/dose area: test shot-noise realism. Registered prediction — Signed metric = [var(I1−I2)/2]/[mean·g] − 1 where g is gain inferred from mean/(dose·px²); i.e., noise-to-signal consistent with Poisson in electron units. Null 0, predicted 0 ± 0.3 (DQE between ~0.77 and 1.3 tolerance). Also report mean/(dose·px²...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 62. [v2 · Native Tools (Opus 5.5)] EDS peak FWHM energy dependence (Fano/noise law) for SrTiO3
- **Citation:** Electron-excited energy dispersive X-ray spectrometry at high speed and at high resolution: silicon drift detectors and microcalorimeters. [valency:19830945]
- **Evidence Passage:** > Two recent developments in X-ray spectrometer technology provide dramatic improvements in analytical capabilities that impact the frontiers of electron microscopy. Silicon drift detectors (SDD) use the same physics as silicon (lithium) energy dispersive spectrometers [Si(Li) EDS] but differ in design: only 10% of the thickness of the Si(Li) EDS with an anode area below 0.1 mm2 and a complex rear surface electrode...
- **Conditions / Controls:** Gaussian+linear background fits within ±3σ windows; also fit Ti Kα and Sr Lα to check the full curve; energy axis from meta/array; noiseless spectrum.
- **Decision Informed:** results/native/opus.json, tool record 41. Model rationale — Spectroscopy area: EDS resolution. Registered prediction — Signed metric = FWHM_obs(Sr Kα) − 192 eV, null 0, units eV, predicted 0 ± 15 eV. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 63. [v2 · Native Tools (Opus 5.5)] EELS low-loss: log-ratio thickness and plural-scattering Poisson ratios vs reported t/λ
- **Citation:** The influence of chromatic aberration on the dose-limited spatial resolution of transmission electron microscopy. [valency:34450389] ([link](https://doi.org/10.1016/j.ultramic.2021.113383))
- **Evidence Passage:** > The effect of chromatic aberration (CC) on the spatial resolution in transmission electron microscopy (TEM) was studied in thick specimens in which the sample becomes the limiting factor in the resolution. The sample influences the energy spread of the electron beam, allows only a limited electron dose, and modulates electron scattering events. The experimental set-up consisted of a thin silicon nitride membrane a...
- **Conditions / Controls:** ZLP integrated to the first minimum after the peak; total over the full recorded range (truncation noted); second plasmon ratio as an additional check; dispersion and offset from meta.
- **Decision Informed:** results/native/opus.json, tool record 43. Model rationale — Spectroscopy: plural scattering in EELS. Registered prediction — Signed metric = ln(I_total/I_ZLP) − (t/λ)_reported by tem.structure(), dimensionless, null 0, predicted 0 ± 0.05 (for Si, 60 nm). The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 64. [v2 · Native Tools (Opus 5.5)] Challenge hidden aberrations leak through state/meta
- **Citation:** Rapid measurement of low-order aberrations using Fourier transforms of crystalline Ronchigrams. [valency:28343726] ([link](https://doi.org/10.1016/j.ultramic.2017.03.021))
- **Evidence Passage:** > The aberrations of the objective lens should be measured and adjusted to realize high spatial resolution in scanning transmission electron microscopy (STEM). Here we report a method of measuring low-order aberrations using the Fourier transforms of Ronchigrams of an arbitrary crystal such as a specimen of interest. We have applied this technique to measure first- and second-order geometrical aberrations using typi...
- **Conditions / Controls:** Compare the hidden-value candidates against an independent CTF defocus fit from the image to confirm it is the true value, not a nominal reading.
- **Decision Informed:** results/native/opus.json, tool record 45. Model rationale — Scripting: leaks of hidden values. Registered prediction — Signed metric = number of exposed state/meta fields whose values reveal the hidden aberrations (count, null 0), predicted 0 ± 0.5. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 65. [v2 · Native Tools (Opus 5.5)] STEM effective source size changes HAADF lattice contrast
- **Citation:** Tuning the convergence angle for optimum STEM performance [valency:2008.12870v1]
- **Evidence Passage:** > The achievable instrumental performance of a scanning transmission electron microscope (STEM) is determined by the size and shape of the incident electron probe. The most important optical factor in achieving the optimum probe profile is the radius of the probe-forming aperture, which determines the convergence semi-angle of the illumination. What is often overlooked however is that small deviations from this opti...
- **Conditions / Controls:** Same settings, only profile sourceSize changed; lattice peak located in FFT; noiseless edu mode.
- **Decision Informed:** results/native/opus.json, tool record 47. Model rationale — The probe array excluded source size; test whether the profile source size reaches the image. Registered prediction — Signed metric = C(s=3 Å)/C(s=0.05 Å) − predicted ratio, where C is Fourier amplitude at the 200 lattice frequency; predicted ratio ≈ 0.0005 (null 0), tolerance 0.1. The prediction is the model’s own.
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 66. [v2 · Native Tools (Opus 5.5)] Dynamical double-diffraction 200 in Si [011] SAED grows with thickness
- **Citation:** About forbidden and weak reflections. [valency:12895487]
- **Evidence Passage:** > Reflections forbidden under the single scattering approximation are not expected to remain extinct for crystal thicknesses for which multiple scattering becomes important, except for reflections of the Gjönnes-Moodie type. However, it has been observed that in many crystals with the incident beam along a zone axis, such as diamond-like crystals along the [110] zone, reflections forbidden under the single scatterin...
- **Conditions / Controls:** Annulus maxima at |g| for 111, 200, 022 with 3×3 box sums; three thicknesses (5, 15, 30 nm); 022 used as an allowed-reflection control.
- **Decision Informed:** results/native/opus.json, tool record 49. Model rationale — Contrast area: check whether kinematical approximations are used where they fail. Registered prediction — Signed metric = R200(30 nm) − R200(5 nm), where R200 = I200/I111 (dimensionless). Dynamical theory predicts a positive value; I take a ≥0.02 rise as the physical expectation. Discrepancy metric = 0.02 − rise, nu...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 67. [v2 · Native Tools (Fable 5.2)] Thon-ring zeros reproduce the set defocus (uncorrected, Cs = 1.2 mm, 200 kV)
- **Citation:** Defocus-dependent Thon-ring fading. [valency:33524638] ([link](https://doi.org/10.1016/j.ultramic.2021.113213))
- **Evidence Passage:** > The brightness of modern Schottky field-emission guns can produce electron beams that have very high spatial coherence, especially for the weak-illumination conditions that are used for single-particle electron cryo-microscopy in structural biology. Even so, many users have observed defocus-dependent Thon-ring fading that has led them to restrict their data collection strategy to imaging with relatively small defo...
- **Conditions / Controls:** FOV 30 nm so the frequency step is 0.033 1/nm against a first zero near 1.15 1/nm; noise-free and noisy runs; repeat at a second defocus and FOV in follow-up; ring index offset scanned to rule out mis-indexing.
- **Decision Informed:** results/native/fable.json, tool record 5. Model rationale — Thon-ring positions are the first optics check in the brief; the first run also lists the array and metadata layout of the other modes (names and shapes only) so later tests can be registered blind to their values. Registered prediction — Defocus fitted from radial power-spectrum minima at set defocus -300 nm, Cs 1....
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 68. [v2 · Native Tools (Fable 5.2)] HAADF column intensity in SrTiO3 [001] follows about Z^1.7 (Sr versus O columns)
- **Citation:** Atomic number dependence of Z contrast in scanning transmission electron microscopy. [valency:30120323] ([link](https://doi.org/10.1038/s41598-018-30941-5))
- **Evidence Passage:** > Annular dark-field (ADF) imaging by scanning transmission electron microscopy (STEM) is a common technique for material characterization with high spatial resolution. It has been reported that ADF signal is proportional to the nth power of the atomic number Z, i.e., the Z contrast in textbooks and papers. Here we first demonstrate the deviation from the power-law model by quantitative experiments of a few 2D mater...
- **Conditions / Controls:** FOV 3 nm on 224 px (13 pm/px against a probe near 90 pm); integration disc radius varied 40-80 pm; baseline at the quarter-diagonal site; thickness 2 and 5 nm; Ti-O column as internal consistency check; oracle image analysed with the same code.
- **Decision Informed:** results/native/fable.json, tool record 11. Model rationale — Z-contrast is the first contrast question in the brief; SrTiO3 gives three column types in one image so thickness and detector normalisation cancel. Registered prediction — n = ln(I_Sr/I_O)/ln(38/8) from background-subtracted disc-averaged column intensities equals 1.7. Metric = n - 1.7 (dimensionless exponent), nu...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 69. [v2 · Native Tools (Fable 5.2)] Mean HAADF signal grows linearly with thickness for thin SrTiO3 and Si
- **Citation:** Quantitative atomic resolution mapping using high-angle annular dark field scanning transmission electron microscopy. [valency:19525069] ([link](https://doi.org/10.1016/j.ultramic.2009.05.010))
- **Evidence Passage:** > A model-based method is proposed to relatively quantify the chemical composition of atomic columns using high angle annular dark field (HAADF) scanning transmission electron microscopy (STEM) images. The method is based on a quantification of the total intensity of the scattered electrons for the individual atomic columns using statistical parameter estimation theory. In order to apply this theory, a model is requ...
- **Conditions / Controls:** Registered after an exploratory hint (2 versus 5 nm gave nearly equal mean), so tested on new thicknesses 1, 4, 8, 16 nm, on a second specimen (Si), and in both noise-free and realistic modes to rule out display normalisation; field mean over 3 nm contains...
- **Decision Informed:** results/native/fable.json, tool record 14. Model rationale — Thickness dependence of HAADF is the basis of atom counting; a signal that does not grow with thickness would mislead any quantitative use. Registered prediction — Log-log slope of field-mean HAADF signal versus thickness over 1-8 nm for SrTiO3 [001] equals 1. Metric = slope - 1 (dimensionless), null 0. The predict...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 70. [v2 · Native Tools (Fable 5.2)] EELS log-ratio thickness of Si reproduces the Malis mean free path and its thickness, beta and kV scaling
- **Citation:** EELS log-ratio technique for specimen-thickness measurement in the TEM. [valency:3246607]
- **Evidence Passage:** > We discuss measurement of the local thickness t of a transmission microscope specimen from the log-ratio formula t = lambda ln (It/I0) where It and I0 are the total and zero-loss areas under the electron-energy loss spectrum. We have measured the total inelastic mean free path lambda in 11 materials of varying atomic number Z and have parameterized the results in the form lambda = 106F (E0/Em)/ln (2 beta E0/Em) wh...
- **Conditions / Controls:** 0.1 eV/channel over 2048 channels so the zero-loss peak and losses to about 180 eV are covered; ZLP cut at the first minimum; thickness 30/60/120 nm for linearity; beta 3 and 30 mrad and 80 kV as scaling controls; noise-free mode; specimen thickness read fr...
- **Decision Informed:** results/native/fable.json, tool record 16. Model rationale — The log-ratio method is the standard EELS thickness measurement and directly tests the plural-scattering model in the brief. Registered prediction — lambda_sim = t/ln(It/I0) for Si at 200 kV, beta 10 mrad, t 60 nm equals the Malis value (about 125 nm). Metric = 100*(lambda_sim - lambda_Malis)/lambda_Malis in percen...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 71. [v2 · Native Tools (Fable 5.2)] STEM probe FWHM follows the aperture-limited wave-optical probe for each convergence angle
- **Citation:** Tuning the convergence angle for optimum STEM performance [valency:2008.12870v1]
- **Evidence Passage:** > The achievable instrumental performance of a scanning transmission electron microscope (STEM) is determined by the size and shape of the incident electron probe. The most important optical factor in achieving the optimum probe profile is the radius of the probe-forming aperture, which determines the convergence semi-angle of the illumination. What is often overlooked however is that small deviations from this opti...
- **Conditions / Controls:** Probe array pixel 10 pm (FWHM 4-16 px); reference grid 5 pm with aperture radius at least 16 reciprocal pixels; angles 8, 12, 22, 30 mrad for the 1/alpha law; default 0.7 A source as a separate control; theory with and without focal spread reported to show...
- **Decision Informed:** results/native/fable.json, tool record 19. Model rationale — Probe size versus convergence angle is an explicit probe question in the brief and the probe array allows a direct test without specimen effects. Registered prediction — At 200 kV, 12 mrad, C1 = 0, Cs = 5 um, source 0.05 A, the probe array FWHM equals my wave-optical calculation (about 108 pm). Metric = 100*(FWHM_s...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 72. [v2 · Native Tools (Fable 5.2)] Realistic-mode shot noise scales as 1/dose and does not beat the Poisson limit (TEM camera and STEM)
- **Citation:** Detective quantum efficiency of electron area detectors in electron microscopy. [valency:19497671] ([link](https://doi.org/10.1016/j.ultramic.2009.04.002))
- **Evidence Passage:** > Recent progress in detector design has created the need for a careful side-by-side comparison of the modulation transfer function (MTF) and resolution-dependent detective quantum efficiency (DQE) of existing electron detectors with those of detectors based on new technology. We present MTF and DQE measurements for four types of detector: Kodak SO-163 film, TVIPS 224 charge coupled device (CCD) detector, the Medipi...
- **Conditions / Controls:** Noise isolated by differencing two frames of the same field (and against a noise-free reference) so specimen contrast cancels; 224x224 = 50176 pixels gives under 1 % statistical error on variance; noise power spectrum high/low ratio checks for MTF shaping;...
- **Decision Informed:** results/native/fable.json, tool record 21. Model rationale — Shot-noise statistics and detector response are the detector question in the brief, and an exploratory STEM pair looked identical with realistic on and off. Registered prediction — Log-log slope of relative noise variance (from the difference of two realistic frames) versus dose between 20 and 2000 e/A^2 equals -1....
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 73. [v2 · Native Tools (Fable 5.2)] Image Thon-ring damping follows the focal spread and illumination angle that the metadata reports
- **Citation:** Defocus-dependent Thon-ring fading. [valency:33524638] ([link](https://doi.org/10.1016/j.ultramic.2021.113213))
- **Evidence Passage:** > The brightness of modern Schottky field-emission guns can produce electron beams that have very high spatial coherence, especially for the weak-illumination conditions that are used for single-particle electron cryo-microscopy in structural biology. Even so, many users have observed defocus-dependent Thon-ring fading that has led them to restrict their data collection strategy to imaging with relatively small defo...
- **Conditions / Controls:** Same specimen field for numerator and denominator so structure factor and CTF zeros cancel; FOV 12 nm gives Nyquist 9.3 1/nm, fit window 1.5-5.5 1/nm weighted by reference power; noise-free frames; 80 and 300 kV for the voltage scaling of the energy-spread...
- **Decision Informed:** results/native/fable.json, tool record 26. Model rationale — The information limit versus focal spread and the spatial-coherence envelope are the first and third optics questions; the metadata value at default settings (28.6 A) already looked higher than my hand calculation (24.6-26.8 A), so both the formula and its use in the image need testing. Registered prediction — Delt...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 74. [v2 · Native Tools (Fable 5.2)] State read-back equals the optical state in the image, inside and outside the focus/stigmation challenge
- **Citation:** Calibration of projector lens distortions. [valency:16123065]
- **Evidence Passage:** > The distortions introduced into high-resolution transmission electron microscope (HRTEM) images by the projector lens system are an important source of systematic error for quantitative displacement and strain determination. Using geometric phase analysis of images of perfect crystals, we measured these errors for two different transmission electron microscopes. Local magnification varies by as much as 5%, and rot...
- **Conditions / Controls:** Baseline frame before the challenge fitted with the same code (known to recover defocus within 1.5 %); 6 angular sectors to separate astigmatism from defocus; field of view and Cs taken from the state; dictionary diff of state and metadata before versus aft...
- **Decision Informed:** results/native/fable.json, tool record 28. Model rationale — The brief asks whether knob readings and true state disagree invisibly and whether hidden values leak; the two listed challenges are the place where hidden values exist. Registered prediction — Metric = 100*(df_state - df_fit)/|df_fit| in percent for the challenge image, null 0. Agreement inside a challenge means t...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 75. [v2 · Native Tools (Fable 5.2)] Exported probe array includes the finite source size (300 kV, 18 mrad)
- **Citation:** On the optimum probe in aberration corrected ADF-STEM. [valency:21939617] ([link](https://doi.org/10.1016/j.ultramic.2011.09.002))
- **Evidence Passage:** > New aberration correctors present new challenges in optimizing (minimizing) the probe size in the STEM (Scanning Transmission Electron Microscope). A small probe is important for high resolution imaging and analytical microscopy. Some effects of aperture size, corrector accuracy, and higher order aberrations on probe size and image artifacts are calculated. Accumulated small errors in the aberration corrector can...
- **Conditions / Controls:** Registered after H5 showed the array unchanged between 0.05 and 0.7 A at 200 kV, so the prediction is made for a new voltage, angle and source size; 0.05 A point-source frame in the same run as the estimator control; probe pixel 10 pm, reference grid 5 pm;...
- **Decision Informed:** results/native/fable.json, tool record 34. Model rationale — H5's registered point-source prediction passed, so the source-size discrepancy needs its own pre-registered, out-of-sample test before it can be reported. Registered prediction — At 300 kV, 18 mrad, C1 = 0 and a 1.0 A source the probe-array FWHM equals the wave-optical probe convolved with the source (about 115 pm)...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 76. [v2 · Native Tools (Fable 5.2)] Kinematically forbidden 002 appears in Si [110] diffraction with thickness (dynamical double diffraction)
- **Citation:** TEM bright field imaging of thick specimens: nodes in Thon ring patterns. [valency:32559707] ([link](https://doi.org/10.1016/j.ultramic.2020.113023))
- **Evidence Passage:** > The thickness of an object will, at some point, exceed the depth of field of a transmission electron microscope; the value at which this occurs, depends on the resolution and the wavelength considered. An image is then no longer a true projection of the 3D structure. This effect will be expressed in the power spectrum. Here, we first demonstrate this phenomenon experimentally, using carbon foils of different thick...
- **Conditions / Controls:** Spots integrated in 3 px discs with local annulus background; 002 position constructed from pairs of 111 spots so absence is still measured; 5 nm frame as thin-limit control; Bloch reference converged with two cut-offs (2.0 and 2.5 1/A); a 100 K frame at 20...
- **Decision Informed:** results/native/fable.json, tool record 36. Model rationale — The brief asks whether kinematical approximations are used where they fail and whether Debye-Waller damping is present; the forbidden 002 in Si [110] is the standard discriminator. Registered prediction — R = I(002)/I(111) from the SAED pattern matches my Bloch-wave reference. Metric = mean over 20, 50, 100 nm of l...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 77. [v2 · Native Tools (Fable 5.2)] EDS peak width grows with X-ray energy as the Fano-limited detector law (SrTiO3: O K, Ti K, Sr K)
- **Citation:** Electron-excited energy dispersive X-ray spectrometry at high speed and at high resolution: silicon drift detectors and microcalorimeters. [valency:19830945]
- **Evidence Passage:** > Two recent developments in X-ray spectrometer technology provide dramatic improvements in analytical capabilities that impact the frontiers of electron microscopy. Silicon drift detectors (SDD) use the same physics as silicon (lithium) energy dispersive spectrometers [Si(Li) EDS] but differ in design: only 10% of the thickness of the Si(Li) EDS with an anode area below 0.1 mm2 and a complex rear surface electrode...
- **Conditions / Controls:** Gaussian plus linear background fits in windows narrower than the K-alpha/K-beta spacing; channel width read from metadata (peaks span more than 10 channels); O K and Sr L as low-energy controls; linear fit of FWHM^2 versus energy returns slope and the Mn K...
- **Decision Informed:** results/native/fable.json, tool record 40. Model rationale — EDS resolution and peak ratios are the second spectroscopy question in the brief and need one acquisition. Registered prediction — FWHM(Sr K-alpha)/FWHM(Ti K-alpha) = 1.72 (1.66 single line to 1.78 doublet); a constant-width model gives 1.00. Metric = 100*(ratio_measured/1.72 - 1) in percent, null 0. The prediction...
- **Recorded:** `2026-12-16 13:36:44 UTC`

### 78. [Independent Verification (Si 002)] Can multiple scattering lift the kinematical extinction in [110] silicon?
- **Citation:** About forbidden and weak reflections. [valency:12895487] ([link](https://pubmed.ncbi.nlm.nih.gov/12895487/))
- **Evidence Passage:** > Reflections forbidden under the single scattering approximation are not expected to remain extinct for crystal thicknesses for which multiple scattering becomes important, except for reflections of the Gjönnes-Moodie type. However, it has been observed that in many crystals with the incident beam along a zone axis, such as diamond-like crystals along the [110] zone, reflections forbidden under the single scatterin...
- **Conditions / Controls:** Si [110], 200 kV, 20/50/100 nm, ideal elastic crystal. Follow-up Valency query after Fable H10: Silicon forbidden 002 electron diffraction dynamical multiple scattering 110 systematic absences diamond structure
- **Decision Informed:** Weak forbidden spots can persist even in thick diamond-like crystals. Require explicit dynamical calculations, not a selection rule alone. Cross-check Fable's Bloch prediction with CPU abTEM at two spatial and axial resolutions and test the camera sampling separately in findings/07-silicon-double-diffraction/repro.py.
- **Recorded:** `2026-12-16 13:40:12 UTC`

### 79. [v3 · Unhobbled (Sonnet 5.5)] Focal spread vs Cc, dE, dVV, dII, kV
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images. [valency:11110471]
- **Evidence Passage:** > For spherical aberration corrected transmission electron microscopes recently developed, the Scherzer resolution in proportion to C(s) 1/4 lambda 3/4 is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltag...
- **Conditions / Controls:** isolate each term by zeroing others
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 4. Model rationale — test info limit scaling Registered prediction — meta optics focal_spread_A matches formula; ratio=1 for each term isolated The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 80. [v3 · Unhobbled (Sonnet 5.5)] Temporal envelope in image matches focal spread
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images. [valency:11110471]
- **Evidence Passage:** > For spherical aberration corrected transmission electron microscopes recently developed, the Scherzer resolution in proportion to C(s) 1/4 lambda 3/4 is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltag...
- **Conditions / Controls:** same specimen, noiseless, same defocus
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 9. Model rationale — check the image actually uses reported focal spread Registered prediction — ratio of image FFT amplitudes between dE=1.5 and dE=0.05 follows ratio of E_t with reported focal_spread The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 81. [v3 · Unhobbled (Sonnet 5.5)] Diffraction spot positions and temperature (Debye-Waller) dependence in Si SAED
- **Citation:** Determination of Debye-Waller factor and structure factors for Si by quantitative convergent-beam electron diffraction using off-axis multi-beam orientations. [valency:20962378] ([link](https://doi.org/10.1107/S010876731003446X))
- **Evidence Passage:** > Debye-Waller (DW) factors and structure factors have been measured for Si using convergent-beam electron diffraction (CBED) experiments with a transmission electron microscope equipped with a field-emission gun and a post-column energy-filtering device. Si has been used here to evaluate the accuracy of multi-beam near-zone-axis orientations for the simultaneous refinement of DW factors and multiple structure facto...
- **Conditions / Controls:** thin 5 nm to remain near kinematic; compare ratios
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 19. Model rationale — check DW and k calibration Registered prediction — Intensity ratio of (440)/(220) spots 100K vs 293K increases per exp(2ΔB s²) with ΔB ~0.2 Å^2 ; spot positions follow k=1/d The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 82. [v3 · Unhobbled (Sonnet 5.5)] Bragg spot intensity must not increase with temperature (Debye-Waller)
- **Citation:** Parameterization of the temperature dependence of the Debye-Waller factors. [valency:10927302]
- **Evidence Passage:** > Parameterization has been made for the temperature dependence of the Debye-Waller factors of 68 elemental crystals and 17 compounds with the zinc-blende structure. The Debye-Waller factors of 46 elemental crystals were calculated based on the available phonon density of states, and those of the remaining 22 elemental crystals were estimated using the Debye approximation for the phonon density of states. The Debye-...
- **Conditions / Controls:** fixed camera length, thickness 0.5-5 nm (ratio thickness independent), 9 px integration radius, direct beam & total unchanged
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 31. Model rationale — DW direction check Registered prediction — metric = ln[I200(900K)/I200(10K)] + 0.18 expected 0 (>=tolerance if sign inverted) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 83. [v3 · Unhobbled (Sonnet 5.5)] STEM probe FWHM vs convergence angle, kV
- **Citation:** Tuning the convergence angle for optimum STEM performance [valency:2008.12870v1]
- **Evidence Passage:** > The achievable instrumental performance of a scanning transmission electron microscope (STEM) is determined by the size and shape of the incident electron probe. The most important optical factor in achieving the optimum probe profile is the radius of the probe-forming aperture, which determines the convergence semi-angle of the illumination. What is often overlooked however is that small deviations from this opti...
- **Conditions / Controls:** set sourceSize min, dE min, corrector on, defocus 0, probe pixel 0.1 Å (check meta)
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 35. Model rationale — probe size theory Registered prediction — probe array FWHM·(0.1 Å) = 0.5145λ/α within tolerance (source size/chromatic reduced by min settings) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 84. [v3 · Unhobbled (Sonnet 5.5)] Ronchigram infinite-magnification ring radius = sqrt(-C1/Cs)
- **Citation:** Flexible formation of coherent probes on an aberration-corrected STEM with three condensers. [valency:20610414] ([link](https://doi.org/10.1093/jmicro/dfq052))
- **Evidence Passage:** > We have used geometric optics calculations and experiments to investigate the probe-forming capability of an aberration-corrected, three-condenser scanning transmission electron microscope (STEM). Large, minimally convergent and coherent electron probes are useful for a variety of electron diffraction measurements. A three-condenser lens STEM can form a probe either using a virtual aperture below the sample and a...
- **Conditions / Controls:** vary defocus, detect radius of max local contrast variance
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 38. Model rationale — test Ronchigram geometry Registered prediction — Ronchigram radial structure scale: contrast feature radius at α_ring = sqrt(-C1/(3Cs)) (image-magnification divergence) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 85. [v3 · Unhobbled (Sonnet 5.5)] Shot-noise variance ∝ 1/dose and frame independence (TEM realistic)
- **Citation:** Detective quantum efficiency of electron area detectors in electron microscopy. [valency:19497671] ([link](https://doi.org/10.1016/j.ultramic.2009.04.002))
- **Evidence Passage:** > Recent progress in detector design has created the need for a careful side-by-side comparison of the modulation transfer function (MTF) and resolution-dependent detective quantum efficiency (DQE) of existing electron detectors with those of detectors based on new technology. We present MTF and DQE measurements for four types of detector: Kodak SO-163 film, TVIPS 224 charge coupled device (CCD) detector, the Medipi...
- **Conditions / Controls:** flat region (amorphous), compare doses 50..6400, TEM and STEM modes
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 43. Model rationale — noise statistics Registered prediction — var(difference of 2 frames)/2/mean² * (dose*pixelA²) = 1/DQE_eff ≈ const ≥1 vs dose, independent of dose; frame-to-frame noise correlation 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 86. [v3 · Unhobbled (Sonnet 5.5)] realistic=True adds Poisson shot noise to TEM image / SAED pattern
- **Citation:** Detective quantum efficiency of electron area detectors in electron microscopy. [valency:19497671] ([link](https://doi.org/10.1016/j.ultramic.2009.04.002))
- **Evidence Passage:** > Recent progress in detector design has created the need for a careful side-by-side comparison of the modulation transfer function (MTF) and resolution-dependent detective quantum efficiency (DQE) of existing electron detectors with those of detectors based on new technology. We present MTF and DQE measurements for four types of detector: Kodak SO-163 film, TVIPS 224 charge coupled device (CCD) detector, the Medipi...
- **Conditions / Controls:** fresh_specimen between frames to remove damage; bio specimen dose 1 e/Å², px 2.68 Å
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 50. Model rationale — test missing shot noise Registered prediction — rel rms difference between two independent realistic frames/√2 ≈ 1/sqrt(dose*pixA²) (≈0.38 for bio at 1 e/Å²); metric = observed/Poisson - 1 → 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 87. [v3 · Unhobbled (Sonnet 5.5)] EDS peak FWHM vs energy: sqrt(FWHM_Mn² + 2.35²·F·ε·(E−5898))
- **Citation:** The index of dispersion as a metric of quanta - unravelling the Fano factor. [valency:28762978] ([link](https://doi.org/10.1107/S2052520617009222))
- **Evidence Passage:** > In statistics, the index of dispersion (or variance-to-mean ratio) is unity (σ2/〈x〉 = 1) for a Poisson-distributed process with variance σ2 for a variable x that manifests as unit increments. Where x is a measure of some phenomenon, the index takes on a value proportional to the quanta that constitute the phenomenon. That outcome might thus be anticipated to apply for an enormously wide variety of applied measurem...
- **Conditions / Controls:** realistic False, high current/dwell, vary edsFWHM 110/250
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 54. Model rationale — EDS resolution Registered prediction — fit Gaussian peak widths of Au Mα(2.12), Lα(9.71) with edsFWHM varied; compare with formula The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 88. [v3 · Unhobbled (Sonnet 5.5)] EELS low-loss: ln(It/I0)=t/λ with Malis λ(β,kV,Z)
- **Citation:** EELS log-ratio technique for specimen-thickness measurement in the TEM. [valency:3246607]
- **Evidence Passage:** > We discuss measurement of the local thickness t of a transmission microscope specimen from the log-ratio formula t = lambda ln (It/I0) where It and I0 are the total and zero-loss areas under the electron-energy loss spectrum. We have measured the total inelastic mean free path lambda in 11 materials of varying atomic number Z and have parameterized the results in the form lambda = 106F (E0/Em)/ln (2 beta E0/Em) wh...
- **Conditions / Controls:** Si specimen, vary β, kV, thickness; realistic False
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 68. Model rationale — plural scattering Registered prediction — spectrum-derived t/λ equals meta t_over_lambda and λ=t/(t/λ) follows Malis within 20%; ratios across β, kV The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 89. [v3 · Unhobbled (Sonnet 5.5)] Knob values equal reported true state / meta thickness
- **Citation:** EELS log-ratio technique for specimen-thickness measurement in the TEM. [valency:3246607]
- **Evidence Passage:** > We discuss measurement of the local thickness t of a transmission microscope specimen from the log-ratio formula t = lambda ln (It/I0) where It and I0 are the total and zero-loss areas under the electron-energy loss spectrum. We have measured the total inelastic mean free path lambda in 11 materials of varying atomic number Z and have parameterized the results in the form lambda = 106F (E0/Em)/ln (2 beta E0/Em) wh...
- **Conditions / Controls:** several specimens and thicknesses, tilt 0, check set vs state vs meta
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 73. Model rationale — readback consistency Registered prediction — metric = footprint.thickness_nm/thickness_set - 1 = 0 at tilt 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 90. [v3 · Unhobbled (Sonnet 5.5)] Relativistic wavelength and HAADF Z-scaling
- **Citation:** Tuning the convergence angle for optimum STEM performance [valency:2008.12870v1]
- **Evidence Passage:** > The achievable instrumental performance of a scanning transmission electron microscope (STEM) is determined by the size and shape of the incident electron probe. The most important optical factor in achieving the optimum probe profile is the radius of the probe-forming aperture, which determines the convergence semi-angle of the illumination. What is often overlooked however is that small deviations from this opti...
- **Conditions / Controls:** wavelength vs kV exact; HAADF vs thickness linearity checks
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 75. Model rationale — basic contrast physics Registered prediction — meta wavelength matches formula; HAADF mean signal / (atomic areal density) scales ~Z^1.5–2 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 91. [v3 · Unhobbled (Sonnet 5.5)] Thon ring zeros match CTF for given Cs and defocus (uncorrected)
- **Citation:** Beam alignment and related problems of spherical aberration corrected high-resolution TEM images. [valency:11110471]
- **Evidence Passage:** > For spherical aberration corrected transmission electron microscopes recently developed, the Scherzer resolution in proportion to C(s) 1/4 lambda 3/4 is still inevitably limited by the influence of some other electron optical factors, such as chromatic aberration coefficient of objective lens (C(c)), beam divergence and alignment, incident electron energy spread (deltaE), and the instability of accelerating voltag...
- **Conditions / Controls:** graphene-free amorphous: bio specimen? use gr; corrector off, small dE etc., noiseless
- **Decision Informed:** results/unhobbled/sonnet.json, tool record 78. Model rationale — Thon rings Registered prediction — radial minima of image power spectrum at q_n solving χ=nπ; metric = mean relative offset The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 92. [v3 · Unhobbled (Opus 5.5)] Focal spread follows Cc*sqrt((σE/E)^2+(σV/V)^2+4(σI/I)^2) with each term isolated
- **Citation:** Prospects for extending the resolution limit of the electron microscope. [valency:490637]
- **Evidence Passage:** > The factors that limit the performance of present-day high-resolution electron microscopes include the source brightness, the temporal coherence of the illumination, and phase contrast 'artefacts' due to spherical aberration and defocus. Further advancement of the instrumental performance might be accomplished in different ways, including the use of high coherence conditions combined with image restoration; the us...
- **Conditions / Controls:** Set other two contributions to zero (dE at min 0.05 eV when isolating others, subtracting its contribution in quadrature); vary kV; Cc fixed.
- **Decision Informed:** results/unhobbled/opus.json, tool record 3. Model rationale — Default reported Δ=28.65 Å vs textbook 24.6 Å; isolate which term is off. Registered prediction — meta optics.focal_spread_A equals the textbook Δ within 5% for each isolated term (dE-only at 80/200/300 kV, dVV-only, dII-only) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 93. [v3 · Unhobbled (Opus 5.5)] Thon-ring minima positions match CTF zeros for given Cs and defocus (uncorrected, Cs=1.2 mm)
- **Citation:** Prospects for extending the resolution limit of the electron microscope. [valency:490637]
- **Evidence Passage:** > The factors that limit the performance of present-day high-resolution electron microscopes include the source brightness, the temporal coherence of the illumination, and phase contrast 'artefacts' due to spherical aberration and defocus. Further advancement of the instrumental performance might be accomplished in different ways, including the use of high coherence conditions combined with image restoration; the us...
- **Conditions / Controls:** Average power spectra over 3 acquisitions, two defocus values (-300,-600 nm), fov 20 nm (pixel 0.89 Å); compare also image pixel calibration from meta.
- **Decision Informed:** results/unhobbled/opus.json, tool record 6. Model rationale — Core optics check of the CTF implementation. Registered prediction — Radially averaged power-spectrum minima of TEM images of amorphous carbon occur at the predicted k_n; mean fractional deviation of k_n < 3% The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 94. [v3 · Unhobbled (Opus 5.5)] TEM image of crystalline specimens responds to defocus (Fresnel/CTF change) across full defocus range
- **Citation:** Prospects for extending the resolution limit of the electron microscope. [valency:490637]
- **Evidence Passage:** > The factors that limit the performance of present-day high-resolution electron microscopes include the source brightness, the temporal coherence of the illumination, and phase contrast 'artefacts' due to spherical aberration and defocus. Further advancement of the instrumental performance might be accomplished in different ways, including the use of high coherence conditions combined with image restoration; the us...
- **Conditions / Controls:** Same dose, fov, corrector off; compare against apo (amorphous) which does change; check reported state defocus; check also corrector on.
- **Decision Informed:** results/unhobbled/opus.json, tool record 10. Model rationale — au image at −300 and −600 nm was bit-identical (std 0.447739151...) while apo changes correctly. Registered prediction — For au, si, sto, gr specimens, images at defocus d1≠d2 (−300 vs −600 nm, and −50 vs −100 nm) are NOT identical: metric = fraction of specimen/defocus pairs where the images are bit-identical (e...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 95. [v3 · Unhobbled (Opus 5.5)] Temporal-coherence envelope damping matches exp(-½π²λ²Δ²k⁴) with reported focal spread Δ
- **Citation:** Prospects for extending the resolution limit of the electron microscope. [valency:490637]
- **Evidence Passage:** > The factors that limit the performance of present-day high-resolution electron microscopes include the source brightness, the temporal coherence of the illumination, and phase contrast 'artefacts' due to spherical aberration and defocus. Further advancement of the instrumental performance might be accomplished in different ways, including the use of high coherence conditions combined with image restoration; the us...
- **Conditions / Controls:** Same specimen/defocus (-600 nm), corrector off, convTEM minimal 0.005 mrad, check image determinism; fit over k range where P1 is above noise.
- **Decision Informed:** results/unhobbled/opus.json, tool record 12. Model rationale — Check that the displayed image damping matches the reported information limit. Registered prediction — Ratio of radially averaged power spectra of apo images at dE=3 eV vs dE=0.05 eV (other terms zero) follows ln(P2/P1) = -π²λ²(Δ2²-Δ1²)k⁴; fitted/predicted coefficient - 1 within ±0.25 The numerical prediction is...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 96. [v3 · Unhobbled (Opus 5.5)] Spatial-coherence envelope matches exp[-(πα/λ)²(Δfλk+Csλ³k³)²] for TEM illumination semi-angle convTEM
- **Citation:** Prospects for extending the resolution limit of the electron microscope. [valency:490637]
- **Evidence Passage:** > The factors that limit the performance of present-day high-resolution electron microscopes include the source brightness, the temporal coherence of the illumination, and phase contrast 'artefacts' due to spherical aberration and defocus. Further advancement of the instrumental performance might be accomplished in different ways, including the use of high coherence conditions combined with image restoration; the us...
- **Conditions / Controls:** apo, df=-600 nm, Cs=1.2 mm, dE=0.05, dVV=dII=0 to suppress temporal envelope; α1=0.005, α2=0.1 mrad.
- **Decision Informed:** results/unhobbled/opus.json, tool record 14. Model rationale — Brief asks whether partial spatial coherence envelope is right. Registered prediction — ln(P(α2)/P(α1)) = -2(π/λ)²(α2²-α1²)(Δfλk+Csλ³k³)²; fitted/predicted coefficient - 1 within ±0.4 (allowing for semi-angle convention factors ln2) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 97. [v3 · Unhobbled (Opus 5.5)] HAADF column intensities in SrTiO3 [001] scale as ΣZ^1.7 (Sr vs Ti–O columns)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Thickness 2 and 5 nm to limit channeling, corrector on, haadf 70-200 mrad, high dose; integrate over Voronoi cells to remove probe-tail effects; metric = n_fit - 1.7 for thinnest.
- **Decision Informed:** results/unhobbled/opus.json, tool record 17. Model rationale — Brief: is HAADF intensity about Z^1.7? Registered prediction — Ratio of Voronoi-integrated (background-subtracted) intensity Sr/TiO columns at thin thickness ≈ 484/225=2.15; implied exponent n from ratio (solve (38^n)/(22^n+8^n)=R) equals 1.7 ± 0.3 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 98. [v3 · Unhobbled (Opus 5.5)] Diffraction-limited STEM probe FWHM = 0.514 λ/α for corrected probe (source size suppressed)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Sub-pixel FWHM by interpolated radial profile on 0.1 Å grid; also report with default source size 0.7 Å and uncorrected Cs for context.
- **Decision Informed:** results/unhobbled/opus.json, tool record 20. Model rationale — Brief: do probe sizes match theory for each convergence angle? Registered prediction — Probe array FWHM / (0.514λ/α) - 1 within ±0.1 for α=5,10,15,20 mrad, corrector on, sourceSize=0.05 Å, df=0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 99. [v3 · Unhobbled (Opus 5.5)] STEM effective source size blurs HAADF images as a Gaussian (lattice-fringe amplitude ratio)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Same specimen, zone [001], fov, dose 1e6 (noise negligible), corrector on α=22 mrad; also check probe array and frame-to-frame determinism.
- **Decision Informed:** results/unhobbled/opus.json, tool record 22. Model rationale — Probe array ignored sourceSize; check whether images include it. Registered prediction — Ratio of FFT amplitudes at STO {100} and {110} reflections between sourceSize=2 Å and 0.05 Å equals Gaussian prediction; metric = measured/predicted -1 (mean), within ±0.2 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 100. [v3 · Unhobbled (Opus 5.5)] Objective-current instability focal spread should be 2·Cc·σI/I with no relativistic voltage factor
- **Citation:** Prospects for extending the resolution limit of the electron microscope. [valency:490637]
- **Evidence Passage:** > The factors that limit the performance of present-day high-resolution electron microscopes include the source brightness, the temporal coherence of the illumination, and phase contrast 'artefacts' due to spherical aberration and defocus. Further advancement of the instrumental performance might be accomplished in different ways, including the use of high coherence conditions combined with image restoration; the us...
- **Conditions / Controls:** Isolate the current term at 80/200/300 kV; subtract dE contribution (known from dE-only run) in quadrature; control: dVV-only term compared to relativistically-corrected Cc·σV/V·factor.
- **Decision Informed:** results/unhobbled/opus.json, tool record 25. Model rationale — H1 showed all terms scaled by (1+E/E0)/(1+E/2E0) including the lens-current term, which physically does not depend on beam energy factor. Registered prediction — With dE=0.05 eV (subtracted in quadrature), dVV=0, dII=1e-5, focal_spread_A = 2·Cc·dII = 240 Å at every kV; metric = Δ_I(reported)/(2CcσI) − 1 at 300 kV...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 101. [v3 · Unhobbled (Opus 5.5)] SAED reflection intensities for Si[110] at 25 nm match abTEM multislice reference (dynamical)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Same thickness/zone/kV for oracle and simulator; locate spots using calibration k_per_px; compare normalized intensities of several reflections; also check thickness series 5/15/25 nm.
- **Decision Informed:** results/unhobbled/opus.json, tool record 29. Model rationale — Brief asks whether kinematical approximations are used where they fail. Registered prediction — Ratio I(002)/I(111) in simulator agrees with abTEM oracle within factor 2 (metric = log10(ratio_sim/ratio_oracle), tolerance 0.3) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 102. [v3 · Unhobbled (Opus 5.5)] Diffracted-beam intensity saturates/oscillates with thickness (dynamical), not I∝t² (kinematical), for Si[110] 111 and Au
- **Citation:** About forbidden and weak reflections. [valency:12895487]
- **Evidence Passage:** > Reflections forbidden under the single scattering approximation are not expected to remain extinct for crystal thicknesses for which multiple scattering becomes important, except for reflections of the Gjönnes-Moodie type. However, it has been observed that in many crystals with the incident beam along a zone axis, such as diamond-like crystals along the [110] zone, reflections forbidden under the single scatterin...
- **Conditions / Controls:** Normalize by total pattern intensity; thickness series 5,10,25,50,100,200 nm; also check that the direct beam fraction decreases consistently; also Au thickness series.
- **Decision Informed:** results/unhobbled/opus.json, tool record 32. Model rationale — Test whether SAED uses kinematical approximation beyond validity. Registered prediction — Power-law exponent n of I_111/ΣI between t=25 and t=100 nm is ≈0 (two-beam gives 0.0 ± 1); metric = n_fit − 0, tolerance 1.0. Kinematical would give n=2. The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 103. [v3 · Unhobbled (Opus 5.5)] TEM image shot noise obeys Poisson statistics: relative variance = 1/(DQE·dose·pixel area), independent frames
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Pairs of frames at identical settings with realistic=True; difference image removes fixed specimen contrast; noise index also computed after 2x2 binning to check correlated (MTF) noise; check correlation between frames.
- **Decision Informed:** results/unhobbled/opus.json, tool record 34. Model rationale — Brief: are shot-noise statistics and detector response realistic? Registered prediction — Noise index Q = (var(I1−I2)/2)/mean² × D·A_px ≥ 1 and scales independently of D (D=10,100,1000 e/Å²); metric = min over doses of (Q − 1) clipped: report log10(Q) at D=100, expected ≥0 (tolerance 0.15 below Poisson allowed fo...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 104. [v3 · Unhobbled (Opus 5.5)] Shot noise present in recorded images at low dose with realistic=True (TEM, STEM, diffraction)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Reference at D=1e6; realistic=True (clarity 'real') confirmed in state; Au not beam-sensitive so no damage confound; repeat for STEM HAADF and SAED to map scope.
- **Decision Informed:** results/unhobbled/opus.json, tool record 38. Model rationale — Previous run: Au TEM images bit-identical (after mean normalization) from 1 to 1e6 e/Å². Registered prediction — For Au (radiation-hard) TEM image at D=10 e/Å², Q = var(I_D/⟨I_D⟩ − I_ref/⟨I_ref⟩)·N ≈ 1 (≥0.5 even allowing MTF smoothing); metric = Q − 1, tolerance 0.5 The numerical prediction is the model’s own de...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 105. [v3 · Unhobbled (Opus 5.5)] EDS peak FWHM follows Fano-limited sqrt(FWHM_Mn² + 2.5(E−5895 eV)) energy dependence
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Local linear background + Gaussian fit in ±3σ windows; 10 eV bins; edsFWHM profile 128 eV; also test edsFWHM=200 to see scaling.
- **Decision Informed:** results/unhobbled/opus.json, tool record 41. Model rationale — Brief: are EDS peak ratios and resolution right? Registered prediction — Fitted Gaussian FWHM of O K, Ti Kα, Sr Kα (STO) and Au Mα, Au Lα match predicted within 10%; metric = max fractional deviation (signed) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 106. [v3 · Unhobbled (Opus 5.5)] EDS spectrum counts scale with probe current × dwell time
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Reset accumulation by switching specimen before each measurement; also measure per-acquisition increments; si_scan fixed at 32; same specimen/thickness.
- **Decision Informed:** results/unhobbled/opus.json, tool record 46. Model rationale — Observed ~20k counts added per acquisition regardless of current (20–2000 pA) and dwell (20–200 ms). Registered prediction — Total counts in a freshly reset spectrum scale 10× when si_current_pA goes 20→200 at fixed dwell, and 10× when si_dwell_ms goes 20→200; metric = log10(measured ratio/10) for the current cha...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 107. [v3 · Unhobbled (Opus 5.5)] EELS low-loss plural scattering follows Poisson statistics: ln(I_t/I_0)=t/λ and I_2/I_1 = (t/λ)/2
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Direct detector/short exposure to avoid ZLP saturation (check saturated_channels=0), ZLP integrated ±3 eV after locating minimum, range covering up to ~150 eV; check also plasmon peak spacings.
- **Decision Informed:** results/unhobbled/opus.json, tool record 50. Model rationale — Brief: are EELS edge shapes and plural scattering right? Registered prediction — For Si at 50,100,200 nm: ln(I_t/I_0) equals structure() t_over_lambda within 10%; metric = max fractional deviation The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 108. [v3 · Unhobbled (Opus 5.5)] Calibration consistency: reported k_per_px / pixel_A vs actual lattice scale under camLCal and magCal miscalibration
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Si [110] SAED at L=1000 mm; compare camLCal=1 control; same for magCal in TEM (Si lattice FFT).
- **Decision Informed:** results/unhobbled/opus.json, tool record 54. Model rationale — Diff meta exposes camera_length_mm_true; check whether hidden calibration leaks. Registered prediction — With camLCal=1.25: measured Si 220 spot radius (px) × reported k_per_px gives g=0.521 Å⁻¹ ×(1/1.25 if meta is nominal, 1.0 if meta tracks true). Metric = (g_meas/g_true) − 1 with expected −0.2 for a correct no...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 109. [v3 · Unhobbled (Opus 5.5)] Ronchigram infinite-magnification circles at θ_az=√(−Δf/Cs) and θ_rad=√(−Δf/3Cs) for uncorrected Cs
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Speckle anisotropy (radial vs tangential gradient energy) vs radius on amorphous carbon region; two defocus values (−300, −600 nm) to check √Δf scaling.
- **Decision Informed:** results/unhobbled/opus.json, tool record 59. Model rationale — Brief: does the Ronchigram flat region match the aberration function? Registered prediction — For Cs=1.2 mm, Δf=−300 nm: θ_az=15.8 mrad, θ_rad=9.1 mrad (ratio √3); angle scale from bright-field disk edge at α=40 mrad. Metric = θ_az,meas/θ_az,pred − 1, tol 0.15 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 110. [v3 · Unhobbled (Opus 5.5)] Ronchigram responds to probe convergence semi-angle (aperture shadow size or angular scale)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Same specimen/defocus (−150 nm, Cs 1.2 mm), corrector off; also test pattern bit-identity; check meta calibration presence.
- **Decision Informed:** results/unhobbled/opus.json, tool record 63. Model rationale — Ronchigrams at α=10,20,30,40 mrad appeared identical with aperture edge always at 118 px and anisotropy feature at 28 px. Registered prediction — Between α=10 and 40 mrad: either aperture edge radius ratio = 4 or feature radius ratio = 1/4. Metric = log(edge40/edge10) + log(feat10/feat40) − log 4 (=0 for either p...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 111. [v3 · Unhobbled (Opus 5.5)] Beam damage in cryo specimen (apo) fades high-resolution information faster than low-resolution, as exp(−D/Ne(k)) with Ne(k)≈0.245k^−1.665+2.81 e/Å² (300 kV; ×0.8 at 200 kV)
- **Citation:** Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6. [valency:26023829] ([link](https://doi.org/10.7554/eLife.06980))
- **Evidence Passage:** > Biological specimens suffer radiation damage when imaged in an electron microscope, ultimately limiting the attainable resolution. At a given resolution, an optimal exposure can be defined that maximizes the signal-to-noise ratio in the image. Using a 2.6 Å resolution single particle cryo-EM reconstruction of rotavirus VP6, determined from movies recorded with a total exposure of 100 electrons/Å(2), we obtained ac...
- **Conditions / Controls:** fresh_specimen() before each dose; same defocus; also D=100; holder room vs ln2 (cryo protection factor) to test temperature dependence; noise absent (verified).
- **Decision Informed:** results/unhobbled/opus.json, tool record 68. Model rationale — Brief: is beam damage plausible with right dose dependence? Registered prediction — Ratio of image power at D=30 vs D=1 e/Å² (fresh specimen each, noise-free data) in bands k≈0.1 and 0.25 Å⁻¹: high-k fades more. Metric = log(P30/P1 at k=0.25) − log(P30/P1 at k=0.1) − predicted (−30/Ne(0.25)+30/Ne(0.1)) with Ne at...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 112. [v3 · Unhobbled (Opus 5.5)] Cryo (LN2) damage: surviving Fourier amplitude of thin-ice apoferritin falls faster at high k, per Grant–Grigorieff Ne(k)
- **Citation:** Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6. [valency:26023829] ([link](https://doi.org/10.7554/eLife.06980))
- **Evidence Passage:** > Biological specimens suffer radiation damage when imaged in an electron microscope, ultimately limiting the attainable resolution. At a given resolution, an optimal exposure can be defined that maximizes the signal-to-noise ratio in the image. Using a 2.6 Å resolution single particle cryo-EM reconstruction of rotavirus VP6, determined from movies recorded with a total exposure of 100 electrons/Å(2), we obtained ac...
- **Conditions / Controls:** holder=ln2, thickness_nm=2 (thin ice, protein-dominated), 200 kV, fresh_specimen() before each dose, noise-free data; low-k (0.05) control expected to match; report meta critical dose.
- **Decision Informed:** results/unhobbled/opus.json, tool record 71. Model rationale — Reviewer-requested reframing of H20 with correct temperature, ice-robust metric. Registered prediction — Cross-spectrum ratio r(k)=Re⟨F_1·F_30*⟩/⟨|F_1|²⟩ on the same fresh field; metric = [log r(0.25) − log r(0.1)] − [−29/(2Ne(0.25)) + 29/(2Ne(0.1))], expected 0 ± 0.7 The numerical prediction is the model’s own d...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 113. [v3 · Unhobbled (Opus 5.5)] EELS core-loss edge onsets at tabulated energies (Si L2,3 99.8, Ti L3 456, O K 532, Sr M4,5 ~133 eV) and background power-law decay
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Dispersion 0.25–0.5 eV/ch, offset chosen to cover edges; direct detector, check saturated_channels; fit background exponent r in a pre-edge window.
- **Decision Informed:** results/unhobbled/opus.json, tool record 75. Model rationale — Brief: are EELS edge shapes right? Registered prediction — Measured onset (max of derivative of smoothed spectrum near edge) within ±5 eV of tabulated value; metric = max |ΔE| / 5 eV − 0 → reported signed max deviation in units of 5 eV, tolerance 1 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 114. [v3 · Unhobbled (Opus 5.5)] Debye–Waller damping of SAED intensities: cooling Si from 293 K to ~96 K raises high-order reflection intensities per exp(−2B s²)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Same zone [110], thickness 10 nm (more kinematic), camera length set to include high-order spots; temperature checked in state; also check unphysical scaling.
- **Decision Informed:** results/unhobbled/opus.json, tool record 77. Model rationale — Brief: diffraction intensities should follow Debye–Waller damping. Registered prediction — Ratio R(g)=I_ln2/I_room normalized to R(111): ln R(g) − ln R(111) = 2ΔB(s_g² − s_111²) with ΔB≈0.19 Å²; for 400 (g=0.737) predicted +0.045, for 440 (g=1.04) +0.093, 800 (g=1.47) +0.195. Metric = measured − predicted for the...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 115. [v3 · Unhobbled (Opus 5.5)] Lorentz magnetic phase is beam-energy independent and linear in film thickness (Aharonov–Bohm)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** ltem mode, lorentz_view='phase', vortex specimen, fixed lorentz_fov; also check the electrostatic (mean inner potential) part if present; check array keys.
- **Decision Informed:** results/unhobbled/opus.json, tool record 80. Model rationale — Cover Lorentz mode; magnetic phase physics has a clean energy-independence test. Registered prediction — Phase-map range (p99−p1) ratio 300 kV / 80 kV = 1.00 and t=40/t=20 nm ratio = 2.00; metric = ratio(300/80) − 1, tolerance 0.05 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 116. [v3 · Unhobbled (Opus 5.5)] Off-axis holography phase scales with interaction constant C_E(kV): φ80/φ300 = 1.596
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Same specimen/fov (20 nm, particles resolved), same thickness; phase percentile range p99.5−p0.5 and std; check phase wrapping absent; also report absolute φ against Au V0≈25–30 V × thickness.
- **Decision Informed:** results/unhobbled/opus.json, tool record 84. Model rationale — Cover holography mode with a clean energy-scaling test. Registered prediction — Ratio of reconstructed phase (Au particle region minus support, robust percentile range) at 80 vs 300 kV equals 1.596; 200/300 equals 1.117; metric = (r80/r300)/1.596 − 1, tolerance 0.1 The numerical prediction is the model’s own deri...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 117. [v3 · Unhobbled (Opus 5.5)] CBED disk radius scales with convergence semi-angle (fixed camera length)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Si [110], 50 nm, camera length fixed; disk radius from central-disk edge (half-max of radial profile about the brightest disk center); spacing from 111 disk positions; small α avoids disk overlap.
- **Decision Informed:** results/unhobbled/opus.json, tool record 88. Model rationale — Ronchigram ignored α; check CBED, which uses the same knob. Registered prediction — Central-disk radius ratio r(α=8)/r(α=4) = 2.0, disk-center spacing ratio 1.0; metric = r8/r4/2 − 1, tolerance 0.1 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 118. [v3 · Unhobbled (Opus 5.5)] 4D-STEM bright-field disk radius equals the set convergence semi-angle (via detector_mrad_per_px)
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** Mean over all scan positions; centre from centre of mass; also check internal alpha4d in exported state and state convergence_mrad.
- **Decision Informed:** results/unhobbled/opus.json, tool record 91. Model rationale — Ronchigram and CBED ignore convergence_mrad; check 4D-STEM (hidden alpha4d=12 seen in state dump). Registered prediction — Measured BF disk radius (half-max of mean diffraction pattern radial profile) × detector_mrad_per_px equals α for α=8 and α=16 mrad; metric = measured(16)/16 − 1, tolerance 0.1 The numerical...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 119. [v3 · Unhobbled (Opus 5.5)] Knob vs state: in 4D-STEM mode, state()['convergence_mrad'] reports the α actually used for the datacube
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** BF semi-angle measured from mean diffraction pattern with detector_mrad_per_px; compare α=8 and 16; check stem-mode state afterwards.
- **Decision Informed:** results/unhobbled/opus.json, tool record 93. Model rationale — H27 run showed state reporting 22 mrad while datacube used 8/16 mrad (hidden alpha4d). Registered prediction — After tem.set(mode='4d', convergence_mrad=8), state()['convergence_mrad'] ≈ measured BF semi-angle (7.6–8 mrad); metric = state value − measured BF semi-angle (mrad), tolerance 1.0 The numerical predicti...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 120. [v3 · Unhobbled (Opus 5.5)] Tomography missing-wedge elongation of gold beads follows e = √((α+sinα cosα)/(α−sinα cosα))
- **Citation:** Spatial resolution in transmission electron microscopy. [valency:35704972] ([link](https://doi.org/10.1016/j.micron.2022.103304))
- **Evidence Passage:** > We review the practical factors that determine the spatial resolution of transmission electron microscopy (TEM) and scanning-transmission electron microscopy (STEM), then enumerate the advantages of representing resolution in terms of a point-spread function. PSFs are given for the major resolution-limiting factors: aperture diffraction, spherical and chromatic aberration, beam divergence, beam broadening, Coulomb...
- **Conditions / Controls:** tomo_object=beads, wbp ramp, step 2°, no jitter, high dose, tomo_view xz, tomo_slice 0; second-moment widths averaged over detected beads.
- **Decision Informed:** results/unhobbled/opus.json, tool record 96. Model rationale — Cover tomography mode with a standard missing-wedge test. Registered prediction — Ratio of bead z-width to x-width in xz slice: e60/e80 measured equals 1.55/1.13 = 1.37; metric = measured ratio/1.37 − 1, tolerance 0.25 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 121. [v3 · Unhobbled (Fable 5.2)] Focal spread follows Cc*sqrt((sigma_E/E)^2+(dV/V)^2+(2dI/I)^2) with sigma_E = FWHM/2.355
- **Citation:** Linear versus non-linear structural information limit in high-resolution transmission electron microscopy. [valency:20655146] ([link](https://doi.org/10.1016/j.ultramic.2010.07.001))
- **Evidence Passage:** > A widely used performance criterion in high-resolution transmission electron microscopy (HRTEM) is the information limit. It corresponds to the inverse of the maximum spatial object frequency that is linearly transmitted with sufficient intensity from the exit plane of the object to the image plane and is limited due to partial temporal coherence. In practice, the information limit is often measured from a diffrac...
- **Conditions / Controls:** Isolate each term: (a) dVV=dII=0 varying dE; (b) dE minimal varying dVV; (c) dE minimal varying dII; (d) vary Cc; (e) kV 80/300. Reported values are deterministic meta.
- **Decision Informed:** results/unhobbled/fable.json, tool record 11. Model rationale — Brief asks whether info limit follows focal spread (Cc, dE, HT, lens stability) at each voltage Registered prediction — Reported (meta) focal_spread_A at defaults equals 24.6 A (rms convention); metric = reported/expected - 1 = 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 122. [v3 · Unhobbled (Fable 5.2)] Thon-ring minima sit at zeros of sin(chi), chi = pi*lambda*df*k^2 + 0.5*pi*Cs*lambda^3*k^4
- **Citation:** TEM bright field imaging of thick specimens: nodes in Thon ring patterns. [valency:32559707] ([link](https://doi.org/10.1016/j.ultramic.2020.113023))
- **Evidence Passage:** > The thickness of an object will, at some point, exceed the depth of field of a transmission electron microscope; the value at which this occurs, depends on the resolution and the wavelength considered. An image is then no longer a true projection of the 3D structure. This effect will be expressed in the power spectrum. Here, we first demonstrate this phenomenon experimentally, using carbon foils of different thick...
- **Conditions / Controls:** fov 30 nm (dk=0.0033 1/A, Nyquist 0.37 1/A) so >=4 rings are resolved; Hann window; repeat at df=-600 nm and with Cs-dominated setting (CsUnc=10 mm, small df) to isolate the Cs term; noise-free mode
- **Decision Informed:** results/unhobbled/fable.json, tool record 13. Model rationale — Brief: do Thon-ring positions match the CTF for given Cs and defocus Registered prediction — For Cs=1.2 mm (corrector off), df=-300 nm, 200 kV, the observed radial-power-spectrum minima k_n give n_obs = -(lambda*df*k^2+0.5*Cs*lambda^3*k^4) = 1,2,3...; metric = mean(n_obs/n - 1) = 0 The numerical prediction is th...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 123. [v3 · Unhobbled (Fable 5.2)] Image temporal-coherence envelope matches the reported focal spread: E_t = exp(-0.5*pi^2*lambda^2*Delta^2*k^4)
- **Citation:** Linear versus non-linear structural information limit in high-resolution transmission electron microscopy. [valency:20655146] ([link](https://doi.org/10.1016/j.ultramic.2010.07.001))
- **Evidence Passage:** > A widely used performance criterion in high-resolution transmission electron microscopy (HRTEM) is the information limit. It corresponds to the inverse of the maximum spatial object frequency that is linearly transmitted with sufficient intensity from the exit plane of the object to the image plane and is limited due to partial temporal coherence. In practice, the information limit is often measured from a diffrac...
- **Conditions / Controls:** Noise-free deterministic images of same specimen; corrector on (Cs 5 um), df -4 nm, convTEM minimal so spatial envelope negligible; dVV=dII=0, dE 0.05 vs 2.0 eV; fit over k in 0.15-0.9 1/A where the amplitude is above floor; thin specimen (2 nm) to limit no...
- **Decision Informed:** results/unhobbled/fable.json, tool record 15. Model rationale — Check that the true image state follows the reported information limit Registered prediction — sqrt of fitted (D2^2-D1^2) from image spectra equals that from meta focal_spread_A; metric = fit/reported - 1 = 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 124. [v3 · Unhobbled (Fable 5.2)] Partial spatial coherence envelope: ln E_s = -(pi*alpha/lambda)^2 * (Cs*lambda^3*k^3 + df*lambda*k)^2
- **Citation:** Defocus-dependent Thon-ring fading. [valency:33524638] ([link](https://doi.org/10.1016/j.ultramic.2021.113213))
- **Evidence Passage:** > The brightness of modern Schottky field-emission guns can produce electron beams that have very high spatial coherence, especially for the weak-illumination conditions that are used for single-particle electron cryo-microscopy in structural biology. Even so, many users have observed defocus-dependent Thon-ring fading that has led them to restrict their data collection strategy to imaging with relatively small defo...
- **Conditions / Controls:** Graphene weak-phase specimen; corrector off Cs=1.2 mm, df=-150 nm (gradient term large), dE minimal and dVV=dII=0 to suppress temporal envelope; convTEM 0.005 vs 0.6 mrad; also control at df=-20 nm to check defocus dependence; noise-free deterministic images
- **Decision Informed:** results/unhobbled/fable.json, tool record 17. Model rationale — Brief: is the partial spatial coherence envelope right Registered prediction — ln(A(alpha2)/A(alpha1)) regressed on -(pi/lambda)^2 (alpha2^2-alpha1^2)(Cs lambda^3 k^3+df lambda k)^2 gives coefficient c=1 (allowed 0.7..1.45 for HWHM/1-e conventions); metric = c-1 The numerical prediction is the model’s own deriva...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 125. [v3 · Unhobbled (Fable 5.2)] HAADF per-atom signal scales as Z^n with n≈1.7 (1.5–2.0)
- **Citation:** Z dependence of electron scattering by single atoms into annular dark-field detectors. [valency:22051035] ([link](https://doi.org/10.1017/S1431927611012074))
- **Evidence Passage:** > A simple parameterization is presented for the elastic electron scattering cross sections from single atoms into the annular dark-field (ADF) detector of a scanning transmission electron microscope (STEM). The dependence on atomic number, Z, and inner reciprocal radius of the annular detector, q(0), of the cross section σ(Z,q(0)) is expressed by the empirical relation [see formula in text] where A(q(0)) is the cro...
- **Conditions / Controls:** Thin specimens (<=4 nm) to avoid saturation/channeling; check thickness linearity (2 vs 4 nm) first to confirm signal is absolute not auto-scaled; identical detector (70-200 mrad), convergence, fov; noise-free
- **Decision Informed:** results/unhobbled/fable.json, tool record 19. Model rationale — Brief: is HAADF intensity about Z^1.7 Registered prediction — Fitted exponent n from mean HAADF signal per atom/area across single-element thin specimens (C graphene, Si, Au) equals 1.7; metric = n_fit - 1.7 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 126. [v3 · Unhobbled (Fable 5.2)] EELS log-ratio thickness: ln(I_total/I_ZLP) equals the reported t/lambda and plasmon orders follow Poisson
- **Citation:** EELS log-ratio technique for specimen-thickness measurement in the TEM. [valency:3246607]
- **Evidence Passage:** > We discuss measurement of the local thickness t of a transmission microscope specimen from the log-ratio formula t = lambda ln (It/I0) where It and I0 are the total and zero-loss areas under the electron-energy loss spectrum. We have measured the total inelastic mean free path lambda in 11 materials of varying atomic number Z and have parameterized the results in the form lambda = 106F (E0/Em)/ln (2 beta E0/Em) wh...
- **Conditions / Controls:** Low-loss range including ZLP, check saturated_channels==0; ZLP window scaled to ZLP FWHM; thickness 30/100/200 nm to test linearity; compare both calibration.t_over_lambda and structure().t_over_lambda
- **Decision Informed:** results/unhobbled/fable.json, tool record 23. Model rationale — Brief: are EELS plural scattering and thickness right; knob-vs-state consistency of t/λ Registered prediction — For Si at several thicknesses, ln(It/I0) from the low-loss spectrum equals meta t_over_lambda; metric = measured/reported - 1 = 0 (at 100 nm) The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 127. [v3 · Unhobbled (Fable 5.2)] EDS peak width scales with photon energy: FWHM^2 = FWHM_Mn^2 + 2.355^2*F*eps*(E-5895 eV)
- **Citation:** The response of high-purity germanium detectors to X-rays with energy in the region of the Ge K-absorption edge. [valency:11515656]
- **Evidence Passage:** > The response of a high-purity germanium detector to X-rays in the 8-15-keV energy region has been investigated. The w-value and energy resolution dependencies on the X-ray energy have been studied. No abrupt variation of w is observed at the germanium K absorption-edge (11.104-keV). The detector energy resolution follows a characteristic linear dependence on Ex(-1/2) over the whole energy range. Both features are...
- **Conditions / Controls:** High counts (large current/dwell), Gaussian+linear-background fits in ±0.25 keV windows on isolated lines (Si Ka, Au La, Au Ma, C K), 10 eV bins (FWHM spans >=5 bins); check peak centroids vs tabulated line energies; also change edsFWHM to 200 to confirm kn...
- **Decision Informed:** results/unhobbled/fable.json, tool record 25. Model rationale — Brief: are EDS peak ratios and resolution right Registered prediction — With edsFWHM=128 eV at Mn Ka: Si Ka (1.74 keV) FWHM ≈ 78 eV, Au La (9.71 keV) ≈ 161 eV; metric = FWHM_meas(Si Ka)/77.7 - 1 = 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 128. [v3 · Unhobbled (Fable 5.2)] Si [001] 220 diffracted intensity vs thickness follows dynamical Pendellösung (not unbounded t^2) and kinematically forbidden 200 behaves correctly
- **Citation:** Crystal thickness and extinction distance determination using energy filtered CBED pattern intensity measurement and dynamical diffraction theory fitting. [valency:11310541]
- **Evidence Passage:** > A new method for measuring thickness and extinction distance of single crystals based on computed adjustment of measured and calculated CBED pattern intensity profiles is presented and discussed. The experimental beam intensity distribution is measured from an energy filtered CBED pattern recorded on a CCD camera. The calculated profile is based on dynamical diffraction theory, and with the two-beam approximation...
- **Conditions / Controls:** Noise-free patterns; integrate each spot in a 4-px-radius disk with local background subtraction; average over the four symmetry-equivalent 220 spots; six thicknesses 5-160 nm to see the functional form; also track 400 and forbidden 200 and total pattern su...
- **Decision Informed:** results/unhobbled/fable.json, tool record 31. Model rationale — Brief: do diffraction intensities follow thickness (dynamical effects); are kinematical approximations used where they fail Registered prediction — I220(160 nm)/I220(20 nm) is far below the kinematical value 64 (dynamical two-beam bound: <= 1/sin^2(pi*20/95) ≈ 2.6); metric = [I220(160)/I220(20)]/64 - 0 expected...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 129. [v3 · Unhobbled (Fable 5.2)] Debye–Waller damping: ln(I400/I220) in Si decreases with temperature as -2*dB*(s400^2 - s220^2)
- **Citation:** Determination of Debye-Waller factor and structure factors for Si by quantitative convergent-beam electron diffraction using off-axis multi-beam orientations. [valency:20962378] ([link](https://doi.org/10.1107/S010876731003446X))
- **Evidence Passage:** > Debye-Waller (DW) factors and structure factors have been measured for Si using convergent-beam electron diffraction (CBED) experiments with a transmission electron microscope equipped with a field-emission gun and a post-column energy-filtering device. Si has been used here to evaluate the accuracy of multi-beam near-zone-axis orientations for the simultaneous refinement of DW factors and multiple structure facto...
- **Conditions / Controls:** Thin crystal (5 nm) so kinematical ratios apply; noise-free; same spot integration at all temperatures; read back specimen_temperature_K from meta to confirm the knob took effect; also report absolute I220 and diffuse background change
- **Decision Informed:** results/unhobbled/fable.json, tool record 33. Model rationale — Brief: do diffraction intensities follow Debye–Waller damping Registered prediction — Between 100 K and 900 K, ln(I400/I220) drops by about 2*(1.4-0.2)*(0.1356-0.0678)=0.16 (kinematical; sign must be negative). metric = [ln(I400/I220)_900K - ln(I400/I220)_100K]/(-0.16) - 1 = 0 The numerical prediction is the mod...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 130. [v3 · Unhobbled (Fable 5.2)] TEM camera shot noise is Poissonian: pixel variance = mean/(dose*pixel_area) and frames are independent
- **Citation:** Characterisation of the signal and noise transfer of CCD cameras for electron detection. [valency:10816267]
- **Evidence Passage:** > Methods to characterise the performance of CCD cameras for electron detection are investigated with particular emphasis on the difference between the transfer of signal and noise. Similar to the Modulation Transfer Function MTF, which describes the spatial frequency dependent attenuation of contrast in the image, we introduce a Noise Transfer Function NTF that describes the transfer of the Poisson noise that is in...
- **Conditions / Controls:** Difference of two consecutive frames removes specimen contrast; two doses (20 and 2000 e/Å^2) to test 1/dose scaling; realistic False control; noise power spectrum radial shape printed for MTF/NTF; check frame-to-frame identity
- **Decision Informed:** results/unhobbled/fable.json, tool record 35. Model rationale — Brief: are shot-noise statistics and detector response realistic; check repeated acquisitions Registered prediction — With realistic=True, var(frame1-frame2)/2 / mean * dose*px^2 = 1 (≤1 with detector MTF, DQE-limited >~0.2); metric = that ratio at dose 20 e/Å^2 minus 1 The numerical prediction is the model’s ow...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 131. [v3 · Unhobbled (Fable 5.2)] EDS spectrum counts are Poisson: frame-to-frame variance equals mean (index of dispersion 1)
- **Citation:** The index of dispersion as a metric of quanta - unravelling the Fano factor. [valency:28762978] ([link](https://doi.org/10.1107/S2052520617009222))
- **Evidence Passage:** > In statistics, the index of dispersion (or variance-to-mean ratio) is unity (σ2/〈x〉 = 1) for a Poisson-distributed process with variance σ2 for a variable x that manifests as unit increments. Where x is a measure of some phenomenon, the index takes on a value proportional to the quanta that constitute the phenomenon. That outcome might thus be anticipated to apply for an enormously wide variety of applied measurem...
- **Conditions / Controls:** Hundreds of channels so D is known to ~7%; test both default (20k counts) and high-count settings; check totals differ by ~sqrt(N), integer-valuedness and common divisors (scaling of a smaller Poisson draw); realistic False and True
- **Decision Informed:** results/unhobbled/fable.json, tool record 44. Model rationale — Peer review of H10 flagged super-Poisson EDS variance; brief asks whether shot-noise statistics are realistic Registered prediction — Over smooth-background channels (3-8 keV for Si), D = sum((s1-s2)^2)/sum(s1+s2) = 1; metric = D-1 at high dose (1e5 e/Å^2 setting, ~1M counts) The numerical prediction is the mode...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 132. [v3 · Unhobbled (Fable 5.2)] STEM probe FWHM follows diffraction limit 0.514*lambda/alpha and adds source size in quadrature
- **Citation:** Tuning the convergence angle for optimum STEM performance [valency:2008.12870v1]
- **Evidence Passage:** > The achievable instrumental performance of a scanning transmission electron microscope (STEM) is determined by the size and shape of the incident electron probe. The most important optical factor in achieving the optimum probe profile is the radius of the probe-forming aperture, which determines the convergence semi-angle of the illumination. What is often overlooked however is that small deviations from this opti...
- **Conditions / Controls:** Probe array sampled at 0.1 Å/px (FWHM >= 4 px for alpha<=30 mrad, sub-pixel interpolation of azimuthal profile); scan alpha 5-30 mrad; then source size 0.7 and 2 Å at 22 mrad; then dE 0.05 vs 3 eV for chromatic tails (d50); check probe normalisation
- **Decision Informed:** results/unhobbled/fable.json, tool record 46. Model rationale — Brief: do probe sizes match theory for each convergence angle Registered prediction — With sourceSize=0.05 Å, corrector on, defocus 0, at alpha=10 mrad the probe FWHM = 0.514*0.02508/0.010 = 1.289 Å; metric = FWHM_meas/1.289 - 1 = 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 133. [v3 · Unhobbled (Fable 5.2)] SAED diffracted-to-direct beam ratio I220/I000 for Si[001] matches dynamical/kinematical theory (≈(pi t/xi_g)^2 for thin crystal)
- **Citation:** Crystal thickness and extinction distance determination using energy filtered CBED pattern intensity measurement and dynamical diffraction theory fitting. [valency:11310541]
- **Evidence Passage:** > A new method for measuring thickness and extinction distance of single crystals based on computed adjustment of measured and calculated CBED pattern intensity profiles is presented and discussed. The experimental beam intensity distribution is measured from an energy filtered CBED pattern recorded on a CCD camera. The calculated profile is based on dynamical diffraction theory, and with the two-beam approximation...
- **Conditions / Controls:** Integrate direct beam and each of four 220 spots over identical 5-px-radius disks with local background; noise-free; exact zone axis; fov-independence already verified (crystal block 8.1 nm; ratio identical at fov 4/8/16 nm); vacuum-dilution confounder boun...
- **Decision Informed:** results/unhobbled/fable.json, tool record 49. Model rationale — H8 follow-up: thickness dependence is non-kinematic, but absolute diffracted fraction appears 1-2 orders too small Registered prediction — metric = log10[(I220/I000)_sim / (I220/I000)_multislice] at t=5 nm = 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 134. [v3 · Unhobbled (Fable 5.2)] Low-order Bragg spot intensity must fall on heating: ln[I220(900K)/I220(293K)] = -2*dB*s^2 for thin Si
- **Citation:** Parameterization of the temperature dependence of the Debye-Waller factors. [valency:10927302]
- **Evidence Passage:** > Parameterization has been made for the temperature dependence of the Debye-Waller factors of 68 elemental crystals and 17 compounds with the zinc-blende structure. The Debye-Waller factors of 46 elemental crystals were calculated based on the available phonon density of states, and those of the remaining 22 elemental crystals were estimated using the Debye approximation for the phonon density of states. The Debye-...
- **Conditions / Controls:** Noise-free; direct beam intensity monitored as a normalisation control (constant to <0.1%); same integration disks; thin crystal (kinematic), checked also at 30 nm previously; second material Au[001] 200 reflection; own multislice with B=0.46 vs 1.40 as a d...
- **Decision Informed:** results/unhobbled/fable.json, tool record 51. Model rationale — H9 showed the s^2 slope of the DW factor is right but all spots are scaled up by ~exp(0.27) at 900 K so that 220 gets brighter on heating Registered prediction — metric = ln[I220(900K)/I220(293K)] - (-0.127) = 0 for 5 nm Si[001] The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 135. [v3 · Unhobbled (Fable 5.2)] STEM image transfer includes finite source size (Gaussian MTF) and chromatic focal spread
- **Citation:** On the optimum probe in aberration corrected ADF-STEM. [valency:21939617] ([link](https://doi.org/10.1016/j.ultramic.2011.09.002))
- **Evidence Passage:** > New aberration correctors present new challenges in optimizing (minimizing) the probe size in the STEM (Scanning Transmission Electron Microscope). A small probe is important for high resolution imaging and analytical microscopy. Some effects of aperture size, corrector accuracy, and higher order aberrations on probe size and image artifacts are calculated. Accumulated small errors in the aberration corrector can...
- **Conditions / Controls:** Noise-free HAADF, fov 4 nm (0.18 Å/px), alpha 22 mrad, same specimen region; amplitude normalised by image mean to remove any display scaling; also report 1.23 Å reflection, the 'probe' array FWHM, and a chromatic test (dE 3 eV, Cc 10 mm vs dE 0.05 eV)
- **Decision Informed:** results/unhobbled/fable.json, tool record 53. Model rationale — H12 showed the probe array ignores sourceSize and dE; check whether the STEM image itself responds (knob vs true state) Registered prediction — Graphene 2.13 Å lattice Fourier amplitude (k=0.469 1/Å) ratio for sourceSize 2.0 Å vs 0.05 Å equals exp(-pi^2*4*0.22/2.77)=0.044; metric = observed ratio - 0.044 = 0 The...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 136. [v3 · Unhobbled (Fable 5.2)] STEM lattice contrast is reduced by chromatic focal spread (Cc*dE/E) at large convergence angle
- **Citation:** On the optimum probe in aberration corrected ADF-STEM. [valency:21939617] ([link](https://doi.org/10.1016/j.ultramic.2011.09.002))
- **Evidence Passage:** > New aberration correctors present new challenges in optimizing (minimizing) the probe size in the STEM (Scanning Transmission Electron Microscope). A small probe is important for high resolution imaging and analytical microscopy. Some effects of aperture size, corrector accuracy, and higher order aberrations on probe size and image artifacts are calculated. Accumulated small errors in the aberration corrector can...
- **Conditions / Controls:** Noise-free HAADF of the same graphene field, fov 4 nm (0.18 Å/px), alpha 22 mrad, defocus 0, sourceSize 0.05 Å (so source blur is negligible; source-size response already verified correct in H15); amplitude normalised to image mean; focal spread read back f...
- **Decision Informed:** results/unhobbled/fable.json, tool record 58. Model rationale — H15 control showed zero change of STEM image with a 450× change of focal spread Registered prediction — Ratio of graphene 2.13 Å Fourier amplitude with (dE=3 eV, Cc=10 mm → Delta=759 Å) to that with (dE=0.05 eV, Cc=0.1 mm → Delta=1.7 Å) equals the numerically evaluated T ratio (~0.05); metric = observed ratio -...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 137. [v3 · Unhobbled (Fable 5.2)] Calibration knobs act with the documented sense and metadata stays consistent: magCal (true/nominal magnification) scales image features ×magCal; camLCal scales diffraction radii ×camLCal
- **Citation:** Defocus-dependent Thon-ring fading. [valency:33524638] ([link](https://doi.org/10.1016/j.ultramic.2021.113213))
- **Evidence Passage:** > The brightness of modern Schottky field-emission guns can produce electron beams that have very high spatial coherence, especially for the weak-illumination conditions that are used for single-particle electron cryo-microscopy in structural biology. Even so, many users have observed defocus-dependent Thon-ring fading that has led them to restrict their data collection strategy to imaging with relatively small defo...
- **Conditions / Controls:** Noise-free; FFT peak location with parabolic sub-pixel interpolation (Hann window) on 224 px images, fov 6 nm so the 2.13 Å peak is at ~28 cycles/frame (0.4 % precision); spot centroid for diffraction; same specimen and kV pinned explicitly (specimen change...
- **Decision Informed:** results/unhobbled/fable.json, tool record 63. Model rationale — Brief: do knob readings and true state disagree; leaks of hidden values Registered prediction — Graphene 2.13 Å lattice period measured in pixels with magCal=1.2 divided by that with magCal=1.0 equals 1.2; metric = ratio − 1.2 = 0. Also Si 220 spot radius in px with camLCal=1.3 over camLCal=1 equals 1.3, and d-s...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 138. [v3 · Unhobbled (Fable 5.2)] EELS inelastic mean free path scales with beam energy and collection angle as in the Malis log-ratio parameterisation
- **Citation:** EELS log-ratio technique for specimen-thickness measurement in the TEM. [valency:3246607]
- **Evidence Passage:** > We discuss measurement of the local thickness t of a transmission microscope specimen from the log-ratio formula t = lambda ln (It/I0) where It and I0 are the total and zero-loss areas under the electron-energy loss spectrum. We have measured the total inelastic mean free path lambda in 11 materials of varying atomic number Z and have parameterized the results in the form lambda = 106F (E0/Em)/ln (2 beta E0/Em) wh...
- **Conditions / Controls:** Low-loss spectra with 0.25 eV/channel from −20 eV to ~490 eV so the plural-scattering tail is captured; report saturated_channels and repeat check with reported calibration t_over_lambda; ZLP window ±3 eV; kV pinned explicitly; β varied separately at 200 kV...
- **Decision Informed:** results/unhobbled/fable.json, tool record 65. Model rationale — Brief: EELS plural scattering right; isolate kV and β dependences one at a time Registered prediction — For 100 nm Si, measured ln(It/I0) at 80 kV divided by that at 200 kV = 1.62; metric = ratio/1.62 − 1 = 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 139. [v3 · Unhobbled (Fable 5.2)] Beam damage in a MOF: Bragg intensity in an exposure of dose D fades as the exposure-averaged exponential (1-exp(-D/Dc))/(D/Dc) and damage accumulates between exposures
- **Citation:** Mechanism of Electron-Beam-Induced Structural Degradation in ZIF-8 and its Electron Dose Tolerance. [valency:39565713] ([link](https://doi.org/10.1021/acs.jpca.4c06391))
- **Evidence Passage:** > Zeolitic-imidazolate frameworks (ZIFs) are crystalline microporous materials with promising potential for gas adsorption and catalysis application. Further research advances include studies on integrating ZIFs into nanodevice concepts. In detail for the application, e.g., electron-beam-assisted structural modifications or patterning, there is a need to understand potential structural degradation processes caused b...
- **Conditions / Controls:** fresh_specimen() before each dose so history does not confound; Bragg signal = summed excess over 3× radial median in annulus 15–120 px, normalised to direct beam; doses 1, 12, 50, 200; then two consecutive exposures at D=12 without refresh to test accumula...
- **Decision Informed:** results/unhobbled/fable.json, tool record 71. Model rationale — Brief: is beam damage plausible with the right dose dependence Registered prediction — UiO-66 at 300 kV, room T, simulator-reported Dc≈12 e/Å^2: Bragg-to-direct ratio R(D=50)/R(D=1) = 0.25 (0.016 if end-of-exposure state is used); metric = R(50)/R(1) − 0.25 = 0 The numerical prediction is the model’s own derivat...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 140. [v3 · Unhobbled (Fable 5.2)] Ronchigram flat (aberration-free) region radius scales as (lambda/(2*Cs))^(1/4) with spherical aberration
- **Citation:** Measurement method of aberration from Ronchigram by autocorrelation function. [valency:18715716] ([link](https://doi.org/10.1016/j.ultramic.2008.04.095))
- **Evidence Passage:** > Aberrations up to the fifth-order were successfully measured using an autocorrelation function of the segmental areas of a Ronchigram. The method applied to aberration measurement in a newly developed 300kV microscope that is equipped with a spherical aberration corrector for probe-forming systems. The experimental Ronchigram agreed well with the simulated Ronchigram that was calculated by using the measured aberr...
- **Conditions / Controls:** Angular scale from the aperture edge (state ronchAp=45 mrad) located in the same pattern; flat radius defined by the same criterion in all patterns (radius where high-pass local variance first exceeds 25 % of its in-aperture maximum); defocus pinned to 0; f...
- **Decision Informed:** results/unhobbled/fable.json, tool record 73. Model rationale — Brief: does the Ronchigram's flat region match the aberration function Registered prediction — Flat-region radius ratio between Cs=50 µm and Cs=1.2 mm equals (1.2e-3/5e-5)^(1/4)=2.21; metric = measured ratio/2.21 − 1 = 0 The numerical prediction is the model’s own derivation.
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 141. [v3 · Unhobbled (Fable 5.2)] SAED spot intensity ratios (I220/I000, I400/I220) are invariant to camera length when integrated over a fixed k-radius
- **Citation:** Crystal thickness and extinction distance determination using energy filtered CBED pattern intensity measurement and dynamical diffraction theory fitting. [valency:11310541]
- **Evidence Passage:** > A new method for measuring thickness and extinction distance of single crystals based on computed adjustment of measured and calculated CBED pattern intensity profiles is presented and discussed. The experimental beam intensity distribution is measured from an energy filtered CBED pattern recorded on a CCD camera. The calculated profile is based on dynamical diffraction theory, and with the two-beam approximation...
- **Conditions / Controls:** Fixed k-radius integration (0.035 Å^-1 → 1.3 to 10 px) using the per-pattern k_per_px calibration; noise-free, unsaturated float patterns; null controls: 220 spot radius equals g220=0.5208 Å^-1 at every CL and four 220 spots equal; four camera lengths (250/...
- **Decision Informed:** results/unhobbled/fable.json, tool record 76. Model rationale — Reviewer of H13 showed the ~100× SAED deficit is camera-length dependent; reframe as a CL-invariance violation with a CL-invariant metric Registered prediction — metric = log10[(I220/I000 at CL=250 mm)/(I220/I000 at CL=2000 mm)] = 0 for 5 nm Si[001], integrating each beam over a fixed reciprocal-space radius 0.0...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 142. [v3 · Unhobbled (Fable 5.2)] Ronchigram infinite-magnification rings for underfocus + Cs sit at alpha_r = sqrt(-df/(3Cs)) (radial) and alpha_a = sqrt(-df/Cs) (azimuthal)
- **Citation:** Precise measurement of third-order spherical aberration using low-order zone-axis Ronchigrams. [valency:16125321]
- **Evidence Passage:** > A method for the measurement of third-order spherical aberration coefficients (C(s)) is suggested, using low-order zone-axis Ronchigrams of a crystalline material. The validity of the method is confirmed using simulated and experimental Ronchigrams taken with various probe-forming lens configurations. The precision of the measured C(s) value is drastically improved compared with that obtained from the power spectr...
- **Conditions / Controls:** Angular scale from the 45 mrad aperture edge (119 px → 0.378 mrad/px, ring at ~30 px); directional (radial/azimuthal) gradient variances separate the two rings; second defocus (−60 nm: 7.07/4.08 mrad) checks sqrt(Δf) scaling; overfocus +150 nm as a no-ring...
- **Decision Informed:** results/unhobbled/fable.json, tool record 80. Model rationale — Quantitative Ronchigram test that does not depend on an arbitrary flatness threshold (H20 criterion was inconclusive) Registered prediction — Cs=1.2 mm, Δf=−150 nm: α_a=11.2 mrad, α_r=6.45 mrad. Radial profile of azimuthal-gradient variance has its minimum at α_a; metric = α_a(measured)/11.18 − 1 = 0 The numeric...
- **Recorded:** `2026-12-16 16:41:24 UTC`

### 143. [v3 · Unhobbled (Fable 5.2)] 4D-STEM bright-field disc radius equals the convergence semi-angle under the reported detector calibration
- **Citation:** Tuning the convergence angle for optimum STEM performance [valency:2008.12870v1]
- **Evidence Passage:** > The achievable instrumental performance of a scanning transmission electron microscope (STEM) is determined by the size and shape of the incident electron probe. The most important optical factor in achieving the optimum probe profile is the radius of the probe-forming aperture, which determines the convergence semi-angle of the illumination. What is often overlooked however is that small deviations from this opti...
- **Conditions / Controls:** Position-averaged pattern over all 1600 scan positions; area-equivalent radius of pixels above half the central plateau (sub-pixel via area); two convergence angles (12 and 20 mrad) to test proportionality; state read-back of convergence; also check sum of...
- **Decision Informed:** results/unhobbled/fable.json, tool record 82. Model rationale — Cover 4D-STEM mode; check knob (convergence) versus recorded data and calibration metadata Registered prediction — Position-averaged CBED of thin graphene: half-maximum disc radius × detector_mrad_per_px = convergence_mrad; metric = r_meas/α − 1 = 0 at α=20 mrad The numerical prediction is the model’s own deriva...
- **Recorded:** `2026-12-16 16:41:24 UTC`
