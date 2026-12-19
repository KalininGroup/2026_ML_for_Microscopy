# Cascade Hunter: end-to-end results

## Task 2: identify the generating cascade

- **G0 (test)**: current roughness median 4.5e-03, max 2.9e-02; generator without current noise median 5.0e-03, max 2.5e-02, with 0.005 nA median 1.0e-01, max 1.3e-01 -> **NOISE-FREE (same as current_noise=0)**
- **G0 (dev)**: current roughness median 5.9e-03, max 2.5e-02; generator without current noise median 5.0e-03, max 2.5e-02, with 0.005 nA median 1.0e-01, max 1.3e-01 -> **NOISE-FREE (same as current_noise=0)**
- **G1**: operator vs generator 3.0e-14; misfit at the true parameters 4.7e-15
- **Calibration**: tau = 0.439 (dev split fits (.hunt_cache/dev), decide.fit_temperature)
- **Dev (60 maps, answers known)**: true cascade has the lowest misfit on 59/60

```
level   n  exact  near  |dtheta|  |deps|  cover2s
easy    20  1.00   1.00     0.000    0.00     1.00
medium  20  1.00   1.00     0.000    0.00     1.00
hard    20  0.90   0.95     0.005    0.10     0.95
overall (weighted near-hit rate): 0.975
```
- **Test (240 maps; {'easy': 80, 'medium': 80, 'hard': 80})**: best misfit per column median 5.4e-07, 95th pct 1.7e-04, max 1.5e-03; above 1e-3 (no convincing fit): ['pe_1560']; rescued: ['pe_1560', 'pe_2107', 'pe_3701', 'pe_6816', 'pe_7288', 'pe_8906']
- **Submission**: `submissions\hunter_test.csv` (240 rows)

## Task 3: real samples (blind fit; measured twist angle read afterwards)

| panel | channel | cols x bias | best cascade | theta | eps | w0/w1 | chi2/dof | misfit/col | measured twist | top 5 (theta, eps, w0/w1) |
|---|---|---|---|---|---|---|---|---|---|---|
| data_local/oh2021_deviceB/fig1f | didv | 132 x 401 | th1.00_w0.7_xi10_eps4 | 1.00 | 4 | 0.7 | 77 | 0.085 | 1.06 | 1.00, 4, 0.7; 1.02, 6, 0.7; 1.08, 6, 0.7; 1.04, 4, 0.7; 1.08, 4, 0.7 |
| oh2021/fig1c | didv | 472 x 160 | th1.10_xi10_eps5 | 1.10 | 5 | 0.8 | 472 | 0.130 | 1.13 | 1.10, 5, 0.8; 1.08, 4, 0.7; 1.10, 6, 0.8; 1.08, 5, 0.8; 1.08, 6, 0.8 |
| oh2021/fig1d | didv | 101 x 134 | th1.04_w0.9_xi10_eps10 | 1.04 | 10 | 0.9 | 91 | 0.071 | 1.13 | 1.04, 10, 0.9; 1.04, 6, 0.9; 1.08, 8, 0.7; 1.06, 8, 0.7; 1.06, 6, 0.7 |
| wong2020/fig1c_high_res | didv | 260 x 119 | th1.08_w0.7_xi10_eps4 | 1.08 | 4 | 0.7 | 1520 | 0.146 | 1.06 | 1.08, 4, 0.7; 1.10, 5, 0.8; 1.10, 6, 0.8; 1.06, 6, 0.7; 1.08, 6, 0.7 |
| wong2020/fig1c_low_res | didv | 74 x 150 | th1.08_w0.7_xi10_eps4 | 1.08 | 4 | 0.7 | 929 | 0.143 | 1.06 | 1.08, 4, 0.7; 1.08, 5, 0.8; 1.10, 5, 0.8; 1.10, 6, 0.8; 1.06, 4, 0.7 |
| wong2020/fig1c_low_res | didv | 36 x 137 | th1.00_xi10_eps4 | 1.00 | 4 | 0.8 | 259 | 0.126 | 1.06 | 1.00, 4, 0.8; 1.02, 4, 0.7; 1.04, 4, 0.8; 1.06, 4, 0.7; 1.06, 5, 0.8 |
| wong2020/fig1c_low_res | didv | 36 x 137 | th1.08_w0.7_xi10_eps4 | 1.08 | 4 | 0.7 | 1004 | 0.084 | 1.06 | 1.08, 4, 0.7; 1.10, 5, 0.8; 1.10, 6, 0.8; 1.06, 6, 0.7; 1.08, 6, 0.7 |

Fitted instrument parameters of the best cascade:

- data_local/oh2021_deviceB/fig1f: V_cnp -0.275, dV_per_nu 10.1, c_nl -0.08, dE0 -3.32, gamma_tip 4.62, T_exp 6.55, V_mod 3, sigma_E 12.5, sigma_nu 0.268, r_cf 0.3; prior penalty 45.6
- oh2021/fig1c: V_cnp 2.8, dV_per_nu 12.6, c_nl 0.005, dE0 2.38, gamma_tip -8, T_exp 15, V_mod 7.5, sigma_E 20, sigma_nu 0.234, r_cf 1.36e-10; prior penalty 2271.0
- oh2021/fig1d: V_cnp 5.35, dV_per_nu 11.1, c_nl 0.13, dE0 -10, gamma_tip -4.21, T_exp 0.0439, V_mod 0.212, sigma_E 6.88, sigma_nu 0.258, r_cf 0.3; prior penalty 16.4
- wong2020/fig1c_high_res: V_cnp 1.15, dV_per_nu 9.95, c_nl -0.145, dE0 10, gamma_tip -3.87, T_exp 10, V_mod 7.43, sigma_E 9.21, sigma_nu 0.282, r_cf 3.09e-11; prior penalty 408.6
- wong2020/fig1c_low_res: V_cnp 2.53, dV_per_nu 10.2, c_nl 0.13, dE0 -9.1, gamma_tip -8, T_exp 2.94, V_mod 4.76, sigma_E 13.7, sigma_nu 0.266, r_cf 0.045; prior penalty 143.4
- wong2020/fig1c_low_res: V_cnp -1.32, dV_per_nu 8.7, c_nl -0.17, dE0 -10, gamma_tip -8, T_exp 15, V_mod 7.5, sigma_E 20, sigma_nu 0.262, r_cf 0.3; prior penalty 455.6
- wong2020/fig1c_low_res: V_cnp -0.6, dV_per_nu 9.75, c_nl -0.13, dE0 -4.88, gamma_tip -8, T_exp 5.29, V_mod 7.5, sigma_E 10.3, sigma_nu 0.298, r_cf 1.02e-09; prior penalty 418.8

### Beyond the grid: the CT-QMC reference (and the IPT twin) as candidates

- data_local/oh2021_deviceB/fig1f: best IPT node chi2/dof 77; qmc 89, qmc_twin 94
- oh2021/fig1c: best IPT node chi2/dof 472; qmc 731, qmc_twin 503
- oh2021/fig1d: best IPT node chi2/dof 91; qmc 93, qmc_twin 95
- wong2020/fig1c_high_res: best IPT node chi2/dof 1520; qmc 3028, qmc_twin 2002
- wong2020/fig1c_low_res: best IPT node chi2/dof 929; qmc 1469, qmc_twin 1055
- wong2020/fig1c_low_res: best IPT node chi2/dof 259; qmc 270, qmc_twin 276
- wong2020/fig1c_low_res: best IPT node chi2/dof 1004; qmc 1557, qmc_twin 1322

### What drives the fit: chi^2 gap between the best node and the next ones, by region

Regions: columns within 0.2 of an integer filling (resets) or not (plateaus), x energy bands |E| < 10 (pinned peak), 10-30 (branches), > 30 meV. Fractions of the chi^2 difference.

- oh2021_deviceB_fig1f: th1.00_w0.7_xi10_eps4 vs th1.02_w0.7_xi10_eps6 (delta chi2 2.1e+04): near_integer 0-10 +1.28, near_integer 10-30 -3.65, near_integer 30-inf -11.46, plateau 0-10 +9.90, plateau 10-30 +12.77, plateau 30-inf -7.85
- oh2021_deviceB_fig1f: th1.00_w0.7_xi10_eps4 vs th1.08_w0.7_xi10_eps6 (delta chi2 2.8e+04): near_integer 0-10 -0.76, near_integer 10-30 -0.50, near_integer 30-inf -8.33, plateau 0-10 +6.35, plateau 10-30 +8.81, plateau 30-inf -4.57
- oh2021_fig1c: th1.10_xi10_eps5 vs th1.08_w0.7_xi10_eps4 (delta chi2 1.27e+05): near_integer 0-10 +0.41, near_integer 10-30 -0.13, near_integer 30-inf -0.19, plateau 0-10 -0.29, plateau 10-30 +1.25, plateau 30-inf -0.06
- oh2021_fig1c: th1.10_xi10_eps5 vs th1.10_xi10_eps6 (delta chi2 6.24e+05): near_integer 0-10 +0.31, near_integer 10-30 +0.56, near_integer 30-inf +0.51, plateau 0-10 -0.21, plateau 10-30 -0.08, plateau 30-inf -0.08
- oh2021_fig1d: th1.04_w0.9_xi10_eps10 vs th1.04_w0.9_xi10_eps6 (delta chi2 1.27e+03): near_integer 0-10 +20.40, near_integer 10-30 +0.48, plateau 0-10 -18.92, plateau 10-30 -0.96
- oh2021_fig1d: th1.04_w0.9_xi10_eps10 vs th1.08_w0.7_xi10_eps8 (delta chi2 1.74e+03): near_integer 0-10 +8.18, near_integer 10-30 +0.18, plateau 0-10 -6.84, plateau 10-30 -0.52
- wong2020_fig1c_high_res: th1.08_w0.7_xi10_eps4 vs th1.10_xi10_eps5 (delta chi2 4.08e+06): near_integer 0-10 +0.03, near_integer 10-30 +0.27, near_integer 30-inf -0.23, plateau 0-10 -0.04, plateau 10-30 +0.36, plateau 30-inf +0.60
- wong2020_fig1c_high_res: th1.08_w0.7_xi10_eps4 vs th1.10_xi10_eps6 (delta chi2 4.28e+06): near_integer 0-10 +0.02, near_integer 10-30 +0.15, near_integer 30-inf -0.05, plateau 0-10 -0.18, plateau 10-30 +0.18, plateau 30-inf +0.88
- wong2020_fig1c_low_res: th1.08_w0.7_xi10_eps4 vs th1.08_xi10_eps5 (delta chi2 1.2e+05): near_integer 0-10 +0.56, near_integer 10-30 +0.36, near_integer 30-inf +0.98, plateau 0-10 +0.56, plateau 10-30 +0.57, plateau 30-inf -2.02
- wong2020_fig1c_low_res: th1.08_w0.7_xi10_eps4 vs th1.10_xi10_eps5 (delta chi2 1.38e+05): near_integer 0-10 +0.08, near_integer 10-30 +0.23, near_integer 30-inf +0.61, plateau 0-10 -0.17, plateau 10-30 +0.19, plateau 30-inf +0.07
- wong2020_fig1c_low_res_electrons: th1.00_xi10_eps4 vs th1.02_w0.7_xi10_eps4 (delta chi2 1.67e+04): near_integer 0-10 +2.54, near_integer 10-30 -0.15, near_integer 30-inf +0.09, plateau 0-10 -1.68, plateau 10-30 -0.45, plateau 30-inf +0.65
- wong2020_fig1c_low_res_electrons: th1.00_xi10_eps4 vs th1.04_xi10_eps4 (delta chi2 2.88e+04): near_integer 0-10 +1.81, near_integer 10-30 -1.11, near_integer 30-inf +1.01, plateau 0-10 -1.15, plateau 10-30 -1.00, plateau 30-inf +1.44
- wong2020_fig1c_low_res_holes: th1.08_w0.7_xi10_eps4 vs th1.10_xi10_eps5 (delta chi2 1.96e+05): near_integer 0-10 -0.11, near_integer 10-30 +0.15, near_integer 30-inf +0.38, plateau 0-10 -0.41, plateau 10-30 +0.36, plateau 30-inf +0.62
- wong2020_fig1c_low_res_holes: th1.08_w0.7_xi10_eps4 vs th1.10_xi10_eps6 (delta chi2 2.96e+05): near_integer 0-10 -0.12, near_integer 10-30 -0.17, near_integer 30-inf +0.61, plateau 0-10 -0.40, plateau 10-30 +0.09, plateau 30-inf +0.98

### Dip at E_F (missing physics test)

- oh2021_deviceB_fig1f: one dip at every nu -> d 0.79, w 13.9 meV, ranking changed: False; per band of nu (best node, instrument fixed): [-3.5,-3.0) d 0.95, [-3.0,-2.5) d 0.55, [-2.5,-2.0) d 0.00, [-2.0,-1.5) d 0.30, [-1.5,-1.0) d 0.00, [-1.0,-0.5) d 0.00
- oh2021_fig1c: one dip at every nu -> d 0.86, w 11.8 meV, ranking changed: True; per band of nu (best node, instrument fixed): [-4.0,-3.5) d 0.00, [-3.5,-3.0) d 0.00, [-3.0,-2.5) d 0.00, [-2.5,-2.0) d 0.80, [-2.0,-1.5) d 0.90, [-1.5,-1.0) d 0.90, [-1.0,-0.5) d 0.95, [-0.5,+0.0) d 0.95, [+0.0,+0.5) d 0.85, [+0.5,+1.0) d 0.75, [+1.0,+1.5) d 0.85, [+1.5,+2.0) d 0.80, [+2.0,+2.5) d 0.80, [+2.5,+3.0) d 0.00, [+3.0,+3.5) d 0.00, [+3.5,+4.0) d 0.00
- oh2021_fig1d: one dip at every nu -> d 0.95, w 14.6 meV, ranking changed: True; per band of nu (best node, instrument fixed): [-4.5,-4.0) d 0.10, [-4.0,-3.5) d 0.00, [-3.5,-3.0) d 0.10, [-3.0,-2.5) d 0.00, [-2.5,-2.0) d 0.00
- wong2020_fig1c_high_res: one dip at every nu -> d 0.08, w 1.7 meV, ranking changed: False; per band of nu (best node, instrument fixed): [-4.0,-3.5) d 0.55, [-3.5,-3.0) d 0.00, [-3.0,-2.5) d 0.15, [-2.5,-2.0) d 0.00, [-2.0,-1.5) d 0.35, [-1.5,-1.0) d 0.55, [-1.0,-0.5) d 0.70, [-0.5,+0.0) d 0.80, [+0.0,+0.5) d 0.95
- wong2020_fig1c_low_res: one dip at every nu -> d 0.10, w 15.0 meV, ranking changed: False; per band of nu (best node, instrument fixed): [-4.0,-3.5) d 0.00, [-3.5,-3.0) d 0.00, [-3.0,-2.5) d 0.00, [-2.5,-2.0) d 0.00, [-2.0,-1.5) d 0.20, [-1.5,-1.0) d 0.30, [-1.0,-0.5) d 0.55, [-0.5,+0.0) d 0.10, [+0.0,+0.5) d 0.95, [+0.5,+1.0) d 0.85, [+1.0,+1.5) d 0.45, [+1.5,+2.0) d 0.65, [+2.0,+2.5) d 0.25, [+2.5,+3.0) d 0.75, [+3.0,+3.5) d 0.95
- wong2020_fig1c_low_res_electrons: one dip at every nu -> d 0.95, w 11.4 meV, ranking changed: True; per band of nu (best node, instrument fixed): [+0.5,+1.0) d 0.65, [+1.0,+1.5) d 0.65, [+1.5,+2.0) d 0.40, [+2.0,+2.5) d 0.05, [+2.5,+3.0) d 0.20, [+3.0,+3.5) d 0.00, [+3.5,+4.0) d 0.00, [+4.0,+4.5) d 0.00, [+4.5,+5.0) d 0.00
- wong2020_fig1c_low_res_holes: one dip at every nu -> d 0.00, w 14.9 meV, ranking changed: False; per band of nu (best node, instrument fixed): [-3.5,-3.0) d 0.00, [-3.0,-2.5) d 0.00, [-2.5,-2.0) d 0.00, [-2.0,-1.5) d 0.35, [-1.5,-1.0) d 0.10, [-1.0,-0.5) d 0.35, [-0.5,+0.0) d 0.00

### Robust signatures (task 1): pinned fraction per interval, data and theory

W(nu) = weight within 4 meV of E_F over the window mean; pinned = W >= half its maximum. Same extractor for every map (|E| <= 40 meV).

- real wong2020/fig1c_low_res (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3) [3,4)): 0.00/-0.32; 0.38/-0.03; 0.90/-0.04; 0.58/-0.11; 0.00/+0.99; 0.00/+0.96; 0.00/+0.94; 0.00/+0.75; E_F-weight minima -2.10, -1.10, 0.22, 1.52
- real wong2020/fig1c_high_res (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1)): 0.00/-0.67; 0.62/-0.11; 0.62/+0.14; 0.38/+0.74; 0.00/+0.99; E_F-weight minima -2.04, -1.06
- real oh2021/fig1c (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3) [3,4)): 0.06/-0.40; 0.60/-0.01; 0.88/-0.41; 0.00/+0.76; 0.48/-0.23; 0.98/-0.31; 0.42/+0.55; 0.11/-0.36; E_F-weight minima -2.50, 0.00, 2.16, 3.04
- real oh2021_deviceB/fig1f (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1)): 0.38/-0.06; 0.64/+0.20; 1.00/-0.31; E_F-weight minima -2.60
- theory qmc (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3) [3,4)): 0.00/-0.12; 0.44/-0.02; 0.58/+0.03; 0.50/+0.00; 0.52/-0.00; 0.58/+0.03; 0.44/-0.01; 0.00/-0.12; E_F-weight minima -3.12, -2.08, -1.02, 0.00, 1.02, 2.08, 3.12
- theory ../tbg-ipt/runs/qmc_twin (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3) [3,4)): 0.45/-0.14; 0.38/-0.05; 0.42/-0.03; 0.40/-0.02; 0.42/-0.02; 0.40/-0.03; 0.38/-0.05; 0.44/-0.13; E_F-weight minima -2.98, -2.04, -1.06, 0.00, 1.06, 2.06, 2.98
- theory th1.04_xi10_eps6 (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3) [3,4)): 0.51/-0.13; 0.38/-0.05; 0.50/-0.02; 0.50/-0.02; 0.50/-0.02; 0.50/-0.02; 0.38/-0.05; 0.50/-0.09; E_F-weight minima -2.98, -2.10, -1.08, 0.00, 1.08, 2.10, 2.98
- theory th1.06_xi10_eps6 (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3) [3,4)): 0.55/-0.14; 0.38/-0.03; 0.42/-0.01; 0.40/-0.02; 0.42/-0.02; 0.40/-0.01; 0.38/-0.03; 0.54/-0.15; E_F-weight minima -2.98, -2.02, -1.06, -0.06, 1.06, 2.04, 2.98
- theory th1.06_xi10_eps10 (pinned fraction / median dip per interval [-4,-3) [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3) [3,4)): 0.28/-0.06; 0.30/-0.00; 0.58/+0.02; 0.60/+0.04; 0.58/+0.04; 0.60/+0.02; 0.32/-0.00; 0.27/-0.06; E_F-weight minima -2.84, -2.06, -1.08, 0.00, 1.08, 2.08, 2.86
- fit oh2021_deviceB_fig1f (data space): th1.00_w0.7_xi10_eps4 W 0.19, E_c 5.8 meV; th1.02_w0.7_xi10_eps6 W 0.29, E_c 6.7 meV; th1.08_w0.7_xi10_eps6 W 0.24, E_c 6.1 meV; th1.04_w0.7_xi10_eps4 W 0.23, E_c 5.3 meV; th1.08_w0.7_xi10_eps4 W 0.31, E_c 8.1 meV; th1.00_w0.7_xi10_eps4+dip W 0.51, E_c 4.9 meV
- fit oh2021_fig1c (data space): th1.10_xi10_eps5 W 0.61, E_c 5.5 meV; th1.08_w0.7_xi10_eps4 W 0.60, E_c 5.9 meV; th1.10_xi10_eps6 W 0.65, E_c 4.4 meV; th1.08_xi10_eps5 W 0.64, E_c 5.3 meV; th1.08_xi10_eps6 W 0.65, E_c 4.5 meV; th1.00_xi10_eps4+dip W 0.44, E_c 6.5 meV
- fit oh2021_fig1d (data space): th1.04_w0.9_xi10_eps10 W 0.31, E_c 2.4 meV; th1.04_w0.9_xi10_eps6 W 0.26, E_c 2.1 meV; th1.08_w0.7_xi10_eps8 W 0.31, E_c 1.4 meV; th1.06_w0.7_xi10_eps8 W 0.29, E_c 1.3 meV; th1.06_w0.7_xi10_eps6 W 0.29, E_c 1.6 meV; th1.04_w0.9_xi10_eps6+dip W 0.23, E_c 1.6 meV
- fit wong2020_fig1c_high_res (data space): th1.08_w0.7_xi10_eps4 W 0.46, E_c 5.0 meV; th1.10_xi10_eps5 W 0.60, E_c 4.2 meV; th1.10_xi10_eps6 W 0.69, E_c 3.1 meV; th1.06_w0.7_xi10_eps6 W 0.68, E_c 3.9 meV; th1.08_w0.7_xi10_eps6 W 0.68, E_c 3.5 meV; th1.08_w0.7_xi10_eps4+dip W 0.45, E_c 5.0 meV
- fit wong2020_fig1c_low_res (data space): th1.08_w0.7_xi10_eps4 W 0.60, E_c 7.4 meV; th1.08_xi10_eps5 W 0.58, E_c 6.3 meV; th1.10_xi10_eps5 W 0.56, E_c 6.2 meV; th1.10_xi10_eps6 W 0.56, E_c 5.9 meV; th1.06_w0.7_xi10_eps4 W 0.62, E_c 6.6 meV; th1.08_w0.7_xi10_eps4+dip W 0.58, E_c 7.7 meV
- fit wong2020_fig1c_low_res_electrons (data space): th1.00_xi10_eps4 W 0.62, E_c 8.2 meV; th1.02_w0.7_xi10_eps4 W 0.57, E_c 7.1 meV; th1.04_xi10_eps4 W 0.73, E_c 6.9 meV; th1.06_w0.7_xi10_eps4 W 0.58, E_c 6.8 meV; th1.06_xi10_eps5 W 0.62, E_c 6.4 meV; th1.06_xi10_eps5+dip W 0.13, E_c 3.9 meV
- fit wong2020_fig1c_low_res_holes (data space): th1.08_w0.7_xi10_eps4 W 0.44, E_c 7.0 meV; th1.10_xi10_eps5 W 0.28, E_c 5.1 meV; th1.10_xi10_eps6 W 0.36, E_c 2.8 meV; th1.06_w0.7_xi10_eps6 W 0.28, E_c 2.9 meV; th1.08_w0.7_xi10_eps6 W 0.30, E_c 3.0 meV; th1.08_w0.7_xi10_eps4+dip W 0.44, E_c 7.0 meV

### Chemical potential: Zhang 2026 (11.46 K) against the 11.6 K grid

- data: [0,1) amplitude 8.1 meV, reset -0.10; [1,2) amplitude 3.4 meV, reset 0.96; [2,3) amplitude 3.6 meV, reset 2.02; [3,4) amplitude 3.2 meV, reset 3.03
- theory/data sawtooth amplitude: 3.4 (th1.00_w0.7_xi10_eps10) to 9.3 (th1.10_w0.9_xi10_eps4); IPT resets of the closest node: -0.00, 0.80, 1.80, 2.80

### Solver bias: IPT against the CT-QMC reference

- Total width of the pinned windows over nu in [0, 4): **QMC 2.60**; IPT range 1.05-2.15 over the 86 nodes.
- QMC resets: 1.23, 2.27, 3.38
- IPT, theta 1.04, w0/w1 0.8: eps4: 1.40 eps5: 1.50 eps6: 1.65 eps7: 2.05 eps8: 2.05 eps9: 1.90 eps10: 2.00
- IPT, theta 1.06, w0/w1 0.8: eps4: 1.35 eps5: 1.65 eps6: 1.80 eps7: 1.80 eps8: 1.90 eps9: 1.95 eps10: 1.95
- Blind IPT fit of pseudo-experiments drawn from the QMC cascade:
  - noisy-tip, easy: theta 1.02, eps 9, w0/w1 0.8 (best misfit 9.1e-03)
  - warm-broad, easy: theta 1.02, eps 9, w0/w1 0.8 (best misfit 8.8e-03)
  - miscalibrated, easy: theta 1.02, eps 9, w0/w1 0.8 (best misfit 1.1e-02)
  - mixed, easy: theta 1.02, eps 9, w0/w1 0.8 (best misfit 8.6e-03)
  - noisy-tip, medium: theta 1.02, eps 9, w0/w1 0.8 (best misfit 9.0e-03)
  - warm-broad, medium: theta 1.02, eps 9, w0/w1 0.8 (best misfit 8.5e-03)
  - miscalibrated, medium: theta 1.02, eps 9, w0/w1 0.8 (best misfit 1.3e-02)
  - mixed, medium: theta 1.02, eps 9, w0/w1 0.8 (best misfit 8.3e-03)
