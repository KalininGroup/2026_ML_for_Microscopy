# Task 3: fitting real TBG spectra with an IPT grid

Owner D · branch `d/realdata-setup` · 16 Dec 2026

## Executive summary

We fitted the five real tunnelling maps in the bundle (Wong 2020 ×2, Oh 2021, Choi 2021, Zhang 2026)
against the 86 theory cascades, without looking at the authors' twist angles until afterwards.
Three terms used below: a *pinned window* is a filling range where the flat-band peak stays stuck
at zero bias; a *reset* is the filling where it jumps away again; *r\** is the correlation (−1 to 1; 1 = exact match)
between a measured map and its best-matching theory map.

- **Twist angle θ: usable only as a rough guide.** Two of five fits agree with the authors' angle
  (Wong low-res and Choi, both 1.06°). The other three stop at an edge of the theory grid. Two scans
  of the same Wong device differ by 0.06°, three times the scoring tolerance.
- **Dielectric constant ε: we refuse to report it.** The fast solver (IPT) makes pinned windows
  0.30–0.42 narrower in filling than the accurate reference (QMC), and no ε on the grid closes that
  gap (§2.1). Any ε read off a fit is mostly solver error.
- **Tunnelling ratio w0/w1: we refuse to report it.** There is no accurate reference at other
  w0/w1 values to check against, and 4 of 5 fits sit on the 0.7 edge.
- **Same-device check (Wong vs Oh): cannot be decided.** Oh's Methods say the Oh panel in the
  bundle is a different device from Wong's (§4.1). Even ignoring that, our 0.06° same-device
  scatter is as large as the 0.07° difference between the two reported angles.
- **What drives the fit:** the branches at energies beyond 10 meV, not the pinned windows (§5).
- **Is theory missing something? Yes — and reference controls separate the causes.** Real fits
  collect in one corner of the grid (w0/w1 = 0.7, ε = 9–10, θ = 1.06–1.08°; 80 % of A's ±40 mV
  real fits); synthetic maps with very heavy instrument distortion fit just as poorly but rarely
  land there (3/44, 7 %; §2.6, §3.3). Fitting synthetic maps rendered from three QMC references
  separates the three parameters (§2.6): IPT bias explains high ε (120/120 at ε ≥ 9 on unstrained,
  strained, and ordered QMC); strain + relaxation (not the ordered phase) explains w0/w1 = 0.7
  (120/120 vs 0/120 each for unstrained and ordered); and the 0.7 slice edge (ending at θ = 1.08°,
  ε = 10) explains θ. Because these are synthetic maps from reference calculations with only one
  strained calculation (0.15 %, confounded with relaxation), they are not proof that the samples
  are strained, and the ε and w0/w1 refusals still stand. Running the solver beyond the grid
  (1.12–1.16°) and at 6 K did not bring theory closer (§2.4, §6).

| Parameter | Verdict | Why |
|---|---|---|
| θ | provisional | not calibrated on real data; at a grid edge on 3 of 5 panels; same-device scatter 0.06° |
| ε | refused: biased | IPT windows differ from QMC by 0.30–0.42 in filling; no grid ε fixes it (§2.1); matcher lifts unstrained, strained, and ordered QMC (true ε = 6) to ε ≥ 9 on 120/120 each (§2.6, §5.3) |
| w0/w1 | refused: uncalibrated | no QMC reference at other w0/w1; 4 of 5 fits at the 0.7 edge; 0.7 pile-up matches strained + relaxed QMC (120/120), not unstrained or ordered (0/120 each) (§2.6, §5.3) |
| Wong vs Oh same device | refused: imprecise | 0.06° scatter ≈ the 0.07° effect; answer changes with grid extent |
| oh2021/fig1d | refused: unfit | the 1.6-filling zoom-in is too narrow to fit |
| hu2025, xiao2026, yu2022 | refused: different observable | not local dI/dV maps (§1.1) |

"Provisional" means plausible but resting on an untested assumption; "refused" means we decline to
quote a value and say why. The full verdict scheme is defined in the next section.

Status: complete. Sections 1–2 are re-computed by `ch_team.realdata`. Sections 3–6 come from C's
`infer_diagnostics` and B's `features` on `main` (merged 16 Dec), via `scripts/task3_live.py` →
`docs/d_task3_live.json` (D-041). The C-backend table in `worklog_d.md` section 4 predates the D-039
fixes (old 0.5 V pins, the zhang twist-note leak), so none of its numbers are carried over here.

*Update, 17 Dec (added by A on D's behalf):* §2.6 and the notes marked "(A, 17 Dec)" in §3.3, §5.3
and §7 bring in A's controls from `docs/log_c_ml.md` entries 47–55. D's text and numbers above and
below are unchanged.

## How this writeup is organised

The organisers judge Task 3 "on the argument, not on the numbers", on four points. Wording is from
the upstream `omniscale-ai/cascade-hunters` README, section *Explore* (also shipped as the
`cascade_hunters` package description):

| # | Criterion | Where we answer it |
|---|---|---|
| J1 | Which cascade features drive the fit: widths of the pinned windows, reset positions, branch energies | §5 |
| J2 | Consistency: two measurements of the same device (Wong 2020 and Oh 2021) should land at the same point | §4 (Oh's Methods: the bundled Oh panel is a different stack) |
| J3 | Solver bias: IPT makes the pinned windows narrower and the resets earlier, so check against the QMC reference before reading ε off a fit | §2 (measured), §3 (applied) |
| J4 | The code reproduces the fit from the spectra (public repository) | §0, plus blind-fit rules in §3 |

Every parameter gets a **studio-kit-spectro verdict**:

- **supported**: the claim survives every check we have.
- **provisional**: plausible, but rests on an untested assumption.
- **refused**: split into *biased* (the model is systematically wrong here) and *imprecise* (the
  data cannot pin the value down). For datasets we also use *different observable*: the
  measurement isn't a local dI/dV map, so the pipeline doesn't apply.

Verdicts are **blind**. `blind_verdicts()` never sees the authors' twist angle. That angle is
compared only afterwards, in `post_fit_check()` (D-039).

## 0. Reproduce

```bash
./scripts/setup.sh                                  # Python 3.12 venv + dataset
./.venv/bin/python -m pytest -q                     # all tests pass
./.venv/bin/python scripts/task3_live.py            # §§3-6 numbers -> docs/d_task3_live.json (~90 s)
./.venv/bin/python scripts/task3_figures.py         # Plots 1-3 -> figures/task3/*.png (copies committed in docs/figures/task3/)
./.venv/bin/python scripts/check_6k_runs.py         # needs runs/ (solver output, gitignored); else exits with a message
```
```python
from ch_team import realdata as rd
rd.qmc_bias()                 # §2.1, §2.2 (strain_control inside)
rd.qmc_baseline_check()       # §2.3
rd.fit_experiment("wong2020") # §3   (C's infer as backend)
rd.consistency_check()        # §4
```

---

## 1. Observable triage and caveats

### 1.1 Which datasets are dI/dV(V_b, V_g) maps

| Dataset | Observable | Call | Verdict |
|---|---|---|---|
| wong2020 | STM dI/dV on an AA site | fit | – |
| oh2021 | STM dI/dV on an AA site | fit | – |
| choi2021natphys | STM dI/dV, **AB site** (Fig. 4a label), lock-in Y channel | fit, flagged | – |
| zhang2026 | planar tunnelling through 2–6 layer hBN, averaged over the whole sample | fit, flagged | – |
| hu2025 | optical reflectance dR/R0 of a WSe2 exciton sensor (its meta: "This is NOT dI/dV") | not fitted | **refused: different observable** |
| xiao2026 | quantum twisting microscope, three kinds of panel: Fig. 3a/3b momentum scans (dI/dV vs probe rotation and bias at fixed ν); Fig. 4a/4b dI/dV vs bias and gate at one fixed momentum (flat-band region / Γ) with per-pixel ν_2d shear, i.e. momentum-resolved, not the momentum-averaged local A_loc of the IPT grid. `theory/qmc/for_ai.pdf` Slide 5 (`cascade_plot_4`): at Γ "one continuously moving central peak … following μ(ν)", unlike the pinned central peak of the local spectra (Slides 3–4). `mu_*.npz`: μ(ν) curves | not fitted | **refused: different observable** |
| yu2022 | scanning SET, local compressibility dμ/dn | not fitted | **refused: different observable** |

**μ(ν) and compressibility data** (hu2025, yu2022, zhang2026 `fig2b_dmu_dn` / `fig2c_mu`, xiao2026
`mu_*.npz`). `theory/ipt/*.npz` does contain μ(ν), so a separate 1D matcher on μ(ν) is possible in
principle. We refuse these panels here for three reasons, and none of them depends on the fit
results:
- (i) `CascadeMatcher` is calibrated only on 2D dI/dV maps. studio-kit-spectro sets no threshold
  without calibration on the scored quantity, and no μ(ν) pseudo-experiment exists to calibrate on.
- (ii) Călugăru et al. (arXiv:2509.18256) show that IPT's μ(ν) differs from QMC's by up to 10 meV
  at ν ≈ 0.6–0.9. `theory/qmc/` ships no μ(ν) reference to measure that bias the way §2.1 does for
  the windows, so a μ(ν) fit would carry an unquantified solver bias.
- (iii) hu2025 is an indirect optical proxy: exciton reflectance dR/R0 of a WSe2 sensor, not μ.

C independently chose the same four datasets to fit and the same three to leave out (D-036).
`fit_experiment()` returns refused datasets without calling the backend.

### 1.2 Panels: what each one covers, and how hard the axes are pinned

Each value below comes from `panel_meta` through `rd.calibration()`, `rd.pin_kwargs()` and
`rd.panel_flags()`. The ν range uses the authors' gate calibration.

| Panel | Status | V/ν | V_cnp [V] | ν range | bias [mV] | T [K] | B [T] | pin `vcnp_tol` [V] (= 0.05 ν) | flags |
|---|---|---|---|---|---|---|---|---|---|
| wong2020/fig1c_low_res | validated | 9.48 | 0.70 | −5.35..+5.20 | ±75 | ~6 | 0 | 0.474 | – |
| wong2020/fig1c_high_res | validated | 9.48 | 0.70 | −4.29..+0.20 | ±75 | ~6 | 0 | 0.474 | hole side only |
| oh2021/fig1c | validated | 12.12 | 3.5 | −4.41..+4.66 | ±40 | 0.25 | 0 | 0.606 | – |
| choi2021natphys/fig4a | validated | 1.287 | 0.27 | −4.87..+4.45 | ±100 | 0.4 | 0 | 0.064 | – |
| zhang2026/fig1b | validated | 2.225 | 0.834 | −5.77..+5.02 | ±90 | 0.3 | 0 | 0.111 | filling depends on bias (ν_2d) |
| wong2020/fig3a | unvalidated (Device B) | 9.79 | −1.1 | −4.48..+4.71 | ±100 | ~6 | 0 | 0.490 | AB site, 0.2 % heterostrain |
| wong2020/fig3b | unvalidated (Device B) | 9.79 | −1.1 | −4.48..+4.71 | ±100 | ~6 | **9** | 0.490 | Landau quantisation; IPT is zero field |
| oh2021/fig1d | unvalidated | 12.12 | 3.5 | −3.59..−1.94 | ±10 | 0.2 | 0 | 0.606 | zoom-in: 1.65 ν, under the 2 ν minimum |

The 5 default panels (`realdata.VALIDATED_PANELS`) are the primary cascade figure of each paper
(Wong's Fig. 1c at both resolutions). This list was frozen before C's ablation runs. The rest are
opt-in through `fit_experiment(name, key=...)` and come back labelled "unvalidated".
wong2020/fig3a (Device B, AB site, 0.2 % heterostrain, 0 T) is opt-in here, and C later ran it
in `docs/c_j1_ablation.csv` and `docs/c_qmc_strain_j1.csv` under the same pins. Pinned refit:
(1.08, 10, 0.7), r* = 0.510, at_bound = ε, w0/w1, γ_tip, which is +0.03° above the authors' 1.05°.
It is the key strained-QMC showcase (§5.1). zhang2026's
`fig2b_dmu_dn` and `fig2c_mu` aren't dI/dV maps: `build_pe` raises and the panel is returned as
`refused`.

**Pins scale with the lever arm (D-039).** A fixed 0.5 V tolerance was 0.05 ν on Wong but 0.39 ν on
Choi and 0.22 ν on Zhang. That's looser than C's own free-axis bound (±0.211 ν), so on those
panels the pinned fit wasn't pinned at all. The pin is now 0.05 ν, converted to volts per panel,
with `dv_rel_tol = 0.01`.

**Pinning V/ν does not leak θ.** V/ν = e·n_s(θ)/C_g, so a known gate capacitance C_g would turn V/ν
into an angle. But C_g is unknown and differs per device (1.29 V/ν on Choi vs 12.12 V/ν on Oh), and
no forwarded key carries an absolute capacitance or carrier density. Zhang's calibration note gives
only the ratio C_g/C_b ≈ 1/27. So the gate calibration fixes the filling scale only, never θ.
Reporting both the free and the pinned fit keeps that axis constraint visible.

**Blind inputs.** Only the keys in `PANEL_META_ALLOW` reach the fit. Every input is asserted to
contain no "twist" string, and a test checks this on all 8 map panels. This allowlist caught a
leak: zhang2026/fig1b's `twist_angle_note` ("1.06 ± 0.02 … caption says 1.08") reached the fit,
even though a denylist on `twist_angle_deg` was already in place.

### 1.3 Caveats that limit every verdict

Shared by all panels (`CAVEATS["all"]`):

1. **Temperature.** The IPT grid is at 11.6 K; the data were taken at 0.2–6 K. §2.4 tests this for
   6 vs 11.6 K in the symmetric phase only.
2. **Strain and ordered phases.** IPT has neither. In QMC, 0.15 % strain shrinks the pinned
   windows by about as much as IPT's solver bias does (§2.2), so a fit with narrow windows can't
   tell strain from solver bias.
3. **ξ vs ε.** The grid fixes the gate distance at ξ = 10 nm. Both ξ and ε set the screened
   interaction, so a different real gate distance gets absorbed into ε.
4. **Particle–hole symmetry.** IPT spectra satisfy A(ω, −ν) = A(−ω, ν) exactly; real devices
   don't. Electron- and hole-side panels of one device can fit differently, which is why
   wong high_res (hole side only) is our intra-device control (§4).

Per dataset:

- **wong2020:** Fig. 1 is Device A (1.06°; 0.1 % strain per Oh 2021, where it is Device B);
  Fig. 3 is Device B (1.05°, 0.2 % heterostrain).
- **oh2021:** the reported 1.13° is outside the shipped 1.00–1.10° grid, and `params.py` refuses to
  build solver inputs there (D-040 adds off-grid 11.6 K sweeps at 1.12/1.14/1.16°, ε 6 and 8, from
  validated Călugăru table rows, to bracket it); the sample has 0.4 % heterostrain. It's also called "Device A", but it is
  **not** Wong's Device A (§4.1). dI/dV is in arbitrary units.
- **choi2021natphys:** measured on an AB site, while the flat-band f weight (and IPT's local
  spectrum) sits on AA. TBG on WSe2 adds proximity spin–orbit coupling. 0.4 K. Graphite gate, with
  the screening length unknown. Lock-in Y channel (r = 0.76 with numerical dI/dV; X: 0.49).
- **zhang2026:** a sample-averaged planar junction, not an STM point spectrum. A ±22 mV
  phonon-assisted gap dominates exactly where pinning is read. Filling shears with bias
  (−0.012 ν/mV), and the 1D gate axis drops that shear.

---

## 2. Solver bias, strain control and the 6 K check (J3)

![Plot 1](figures/task3/qmc_solver_strain_temp.png)

*Plot 1 (reproduced by `scripts/task3_figures.py`). (a) Pinned windows at |ω| < 4 meV for k = 0, 1, 2. Each bar runs
from the window start to its reset (tick). The dotted lines are QMC #2's resets. The 6 K rows show
non-converged fillings (×) and reset brackets (hatched). (b) QMC #2 scored against all 86 IPT
cascades by the kit's Baseline.*

### 2.1 IPT vs CT-QMC on the one like-for-like reference

Only `theory/qmc/cascade_plot_2` matches the IPT grid's conditions: same THF model, 11.6 K, no
strain, symmetric phase. Its interaction strengths (U = 57.95, W1 = 44.03, J = 16.38 meV) sit
between `th1.04_xi10_eps6` and `th1.06_xi10_eps6`, so we treat it as θ ≈ 1.05°, ε = 6,
w0/w1 = 0.8 (D-036). The other 9 QMC files differ in model, temperature, strain, phase or
observable (`NOT_COMPARABLE`).

Prior work: Călugăru et al. (arXiv:2509.18256) compare IPT with QMC on μ(ν) and find them up to
10 meV apart at ν ≈ 0.6–0.9, with IPT "more Mott-like" and its gaps shifted off the integers; they
do not quantify the pinned-window or reset bias, which is what the table below measures.

Pinning rule, from the organisers' `lorenzo_compare.py`: the peak of A_f + A_c within |ω| ≤ 60 meV
sits within `thr` of zero. Window edges go halfway between pinned and unpinned points.

**IPT twins minus QMC #2, `thr` = 4 meV** (`qmc_bias()`):

QMC windows below are from the ν > 0 side; Δ uses the mean of both sides.

| k (ν in (k, k+1)) | QMC #2 window | IPT window (both twins) | Δwidth | Δreset |
|---|---|---|---|---|
| 0 | [0.16, 0.86], w = 0.70 | [0.35, 0.75], w = 0.40 | **−0.30** | **−0.11** |
| 1 | [1.12, 1.96], w = 0.83 | [1.45, 1.85], w = 0.40 | **−0.42** | **−0.11** |
| 2 | [2.20, 2.95], w = 0.75 | [2.45, 2.85], w = 0.40 | **−0.35** | **−0.10** |

- **Not noise.** The gap between QMC's ν > 0 and mirrored ν < 0 sides is 0.0008 / 0.027 / −0.0002
  in width. Every |Δwidth| is more than 5× that (the test asserts this).
- **Not the threshold.** At 3 / 4 / 5 meV, Δwidth ranges over −0.25…−0.42, −0.30…−0.42 and
  −0.32…−0.39, and Δreset over −0.05…−0.11, −0.10…−0.11 and −0.08…−0.14. The sign never flips.
- **ε can't absorb it.** The mean IPT width at ε = 4…10 is 0.375, 0.400, 0.400, 0.417, 0.450,
  **0.483**, 0.467. That curve peaks at ε = 9, inside the grid, and the QMC mean width (0.757)
  lies above every point on it. So `eps_equiv` is `None`, `unachievable_on_grid` is `True`, and
  there's **no** finite lower bound on the ε bias: the curve doesn't head towards the target at
  the grid edge. Resets barely move with ε either (slope 0.0009 per unit ε: mean reset 1.808 at
  ε = 4 and 1.817 at ε = 5…10), so the reset part of the bias can't be fitted away at all.
- **Scope.** This is a single-point calibration at (θ ≈ 1.05°, ε = 6, w0/w1 = 0.8, 11.6 K, no
  strain). Applying it elsewhere assumes the IPT–QMC gap is the same there.

**Verdict: ε is refused as *biased* on every real panel.** Its pinned windows disagree with QMC
by 0.30–0.42 in ν, and no ε on the grid closes the gap.

### 2.2 Strain control: QMC #3 (0.15 %) minus QMC #2

Same THF model, 11.6 K, symmetric phase. QMC #3 differs from #2 in **two** ways, not one: 0.15 %
strain **and** lattice relaxation (`theory/qmc/for_ai.pdf` Slide 4 and the QMC README: relaxation
"yes" for #3 vs "no" for #2). `strain_control()` therefore measures combined strain + relaxation.

| k | width, no strain | width, 0.15 % strain | Δwidth (strain) | Δreset (strain) | IPT Δwidth / Δreset (§2.1) |
|---|---|---|---|---|---|
| 0 | 0.70 | 0.35 | −0.35 | −0.14 | −0.30 / −0.11 |
| 1 | 0.83 | 0.55 | −0.28 | −0.08 | −0.42 / −0.11 |
| 2 | 0.75 | 0.60 | −0.15 | −0.08 | −0.35 / −0.10 |

Strain of 0.15 % shrinks the |ω| < 4 meV windows and moves the resets earlier, **with the same
sign and the same size as IPT's solver bias.** So narrow windows in real data, which are often
strained (Wong Device A 0.1 %, Wong Device B 0.2 %, Oh 0.4 %), can't be blamed on the solver
alone, and the two effects can't be separated from the windows.

**Guard: strain does not explain wider real windows.** The tension runs the other way too. Strain
*narrows* the pinned windows, the same direction as IPT's bias, so it cannot be the reason real
maps show windows wider than IPT's. Yet strained QMC #3 correlates *better* with the full real maps
than unstrained QMC #2 does. That gain comes from finite-bias, strain-split features, not from the zero-bias windows. Slide 4
lists "persistent maxima at finite bias, swapping between positive and negative ν" for #3. Measured on
this branch, #3 has a 3–20 meV side maximum at 104 of 117 fractional fillings vs 70 of 228 for #2. The
median position is −6.8 meV for ν > 0 and +9.0 meV for ν < 0, so ≈ ±7–9 meV, swapping sign with ν.
These features sit inside the |E| ≤ 10 meV band, which is the band where strained QMC beats the best
IPT cascade in 8/10 cases (§5.1). (The full-map correlation is a teammate's check, not re-computed on
this branch.) We therefore claim only that strain and solver bias are degenerate in the window
widths; we do **not** claim strain accounts for any window being wider than IPT predicts. Assumption: the QMC README doesn't restate θ or ε for #3. If those
differ from #2 as well, this control mixes effects.

### 2.3 What a grid matcher does with a QMC-like spectrum

`qmc_baseline_check()` passes QMC #2 (A_tot rendered as the f channel, nominal axis, no noise)
through the kit's `Baseline` against all 86 IPT cascades. Plot 1(b) shows the result.

| | cascade | r | rank |
|---|---|---|---|
| best | th1.04_xi10_eps10 (θ 1.04°, **ε 10**, w0/w1 0.8) | 0.689 | 1 / 86 |
| true-ε twin | th1.04_xi10_eps6 | 0.537 | **48** / 86 |
| true-ε twin | th1.06_xi10_eps6 | 0.514 | **55** / 86 |
| best w0/w1 = 0.9 | th1.02_w0.9_xi10_eps10 | 0.661 | (Δr = 0.029 to 0.8) |
| best w0/w1 = 0.7 | th1.00_w0.7_xi10_eps10 | 0.633 | |

The best score per ε rises almost monotonically with ε: 0.554 (ε 4), 0.509 (5), 0.613 (6),
0.595 (7), 0.643 (8), 0.670 (9), 0.689 (10). The top 6 cascades are all ε = 9–10. Two
consequences:

- **ε.** On a spectrum whose windows are wider than IPT's, an IPT grid match goes to the largest ε.
  This is the direction of §2.1's bias, so an ε read off a real-data fit isn't calibrated even in
  sign. It also means the bias **can't** explain a real fit landing *low* (e.g. ε = 4), which the
  pre-fix live check (worklog §4) saw on Wong.
- **w0/w1.** 0.8 and 0.9 are 0.03 apart in r, and there's no QMC reference at any other w0/w1.
  **Verdict: w0/w1 is refused as *uncalibrated*.**
- **θ.** The top four are all ε = 10, at θ = 1.04, 1.02, 1.00 and 1.06° (r 0.689–0.672). θ stays
  near the truth (1.05°), but candidates 0.06° apart score within 0.02 of each other, three times
  the ±0.02° tolerance. **Verdict: θ is at best *provisional*** (§3).

The like-for-like A_f + A_c rendering (prototype, not shipped) puts the twins at 49th and 53rd, so
the conclusion doesn't depend on the f-only rendering.

### 2.4 Temperature: 6 K solver runs (D-038)

The solver is pinned at `ea4a28b`, run with `--maxit 200` and `IPT_TERMS=lmf`. A validation sweep
at 11.6 K reproduced the shipped `th1.06_xi10_eps6`: 39/39 points, max gap 0.10, resets
{0.75, 1.85, 2.85, 3.8} identical to the shipped file. Then two sweeps at 6 K:

| run | converged | max ν gap | non-converged ν |
|---|---|---|---|
| θ 1.06°, ε 6, w0/w1 0.8 (next to QMC #2) | 33 / 39 | 0.40 | 0.5, 1.6, 1.7, 1.8, 2.8, 3.8 |
| θ 1.06°, ε 4, w0/w1 0.7 (C's pre-fix pinned Wong fit) | 29 / 39 | 0.40 | 0.5, 0.6, 1.5, 1.6, 1.7, 2.5, 2.6, 2.7, 3.7, 3.8 |

Every non-converged filling lies within 0.15 of a window edge, at all three thresholds.

**Windows at 4 meV, 6 K vs 11.6 K** (`scripts/check_6k_runs.py`; brk = 6 K reset bracket):

| run | k | 6 K | 11.6 K | Δwidth | Δreset | 6 K brk |
|---|---|---|---|---|---|---|
| ε6 w0.8 | 0 | [0.35, 0.75] | [0.35, 0.75] | 0.00 | 0.00 | (0.7, 0.8) |
| | 1 | [1.35, 1.70] | [1.45, 1.85] | −0.05 | −0.15 | (1.5, 1.9) |
| | 2 | [2.35, 2.80] | [2.45, 2.85] | +0.05 | −0.05 | (2.7, 2.9) |
| ε4 w0.7 | 0 | [0.35, 0.55] | [0.35, 0.65] | −0.10 | −0.10 | (0.4, 0.7) |
| | 1 | [1.15, 1.60] | [1.35, 1.75] | +0.05 | −0.15 | (1.4, 1.8) |
| | 2 | [1.95, 2.05] + [2.15, 2.60] | [2.25, 2.75] | +0.05 (fragments summed) | −0.15 | (2.4, 2.8) |

- The only 6 K window bracketed as tightly as at 11.6 K (ε6, k = 0) doesn't move: 0.00 / 0.00.
- Every reset shift above 0.1 sits inside a 0.3–0.4 bracket made by non-converged points, so
  shifts up to about ±0.15 can be neither confirmed nor excluded.
- 2D check against wong2020 fig1c (both panels, pinned and nominal axes): 6 K minus 11.6 K, with
  the same ν points removed from both, changes r by −0.007 to +0.028, with mixed sign. Removing
  those points from the 11.6 K cascade alone moves r by up to 0.034, and the best shipped match is
  0.19–0.21.

**Conclusion, scoped:** at the resolution these runs allow, we see no evidence that thermal
smearing between 6 and 11.6 K in the symmetric phase changes the pinned windows or brings IPT
closer to Wong. That's weak evidence. It says nothing about 0.2–0.4 K ordered-phase physics
(Oh, Choi, Zhang): IPT has no ordered phase, and 0.25 K is below its frequency step. Temperature is
**not** used as a correction term.

**Synthesis, kept to what each piece shows.** Symmetric-phase IPT barely changes between 11.6 and
6 K (above). The real maps go the other way: across devices measured at 2–20 K they fit the IPT
grid *worse* as T drops (teammate's cross-dataset check, not re-computed here). Both facts together
point at physics IPT does not contain. The candidate is the ordered phase that CT-QMC finds at
5.8 K (`cascade_plot_5`, K-IVC / VP), not thermal smearing. `theory/qmc/for_ai.pdf` Slide 6 gives
the mechanism: in the ordered phase the fractional-filling spectrum has "two peaks symmetric around
0 … and a small central spectral minimum" plus a "harder gap at integer fillings". Symmetric IPT
instead puts a single peak at E = 0, so cold maps can diverge from it even with perfect parameters.
Slides 9–11 (`temperature_plot_1–3`, symmetric phase) independently support the null 6 vs 11.6 K
result: thermal smearing of the peaks sets in only around 200 K (ν = −2, −1.5) and 100 K (ν = 0),
far above both temperatures. This does **not** mean 11.6 K is the
optimal temperature for Choi (0.4 K) or any other sample. It means the symmetric-phase grid misses
low-T physics at every temperature we can run.

### 2.5 What §2 means for the fits

| Effect on pinned windows | Size (Δwidth, k = 0..2) | Sign | Can the grid absorb it? |
|---|---|---|---|
| IPT vs CT-QMC (solver) | −0.30 / −0.42 / −0.35 | narrower, earlier resets | no (ε curve peaks inside the grid) |
| 0.15 % strain (QMC) | −0.35 / −0.28 / −0.15 | narrower, earlier resets | no: IPT has no strain |
| 6 K vs 11.6 K (IPT) | 0.00 where resolved; otherwise ≤ ±0.15, unresolved | mixed | not needed at this resolution |

### 2.6 What the IPT library does with strained and ordered QMC (A, 17 Dec; log entries 47–55)

![Strain signature](figures/a_strain_signature.png)

*Plot (reproduced by `python scripts/a_figure_strain.py`; copy committed in `docs/figures/`). Fraction of fits at w0/w1 = 0.7
(left) and at ε ≥ 9 (right): real ±40 mV fits (A's `results/real_samples_a.csv`) vs synthetic maps
rendered from three QMC references and fitted with the 86-cascade IPT library.*

§2.3 fitted one clean QMC spectrum. A's entries render the QMC references through the organisers'
forward model (medium and hard distortion, identical instrument draws for every source), fit them
with C's matcher exactly as the real data, and count where the fits land. Every test's rules were
logged before it ran.

| Source (truth θ 1.05, ε 6, w0/w1 0.8) | w0/w1 = 0.7 | ε ≥ 9 | most common fit | entry |
|---|---|---|---|---|
| QMC #2, unstrained, 11.6 K | **0 / 120** | 120 / 120 | 1.02 / 9 / 0.8 | 54 |
| QMC #3, 0.15 % strain + relaxation, 11.6 K | **120 / 120** | 120 / 120 | 1.02 / 9 / 0.7 | 54 (118/120 on a wider window, entry 52) |
| QMC #5, ordered (K-IVC), 5.8 K | **0 / 120** | 120 / 120 | 1.00 / 10 / 0.9 | 54 |
| Real STM, ±40 mV fits | 15 / 16 | 13 / 16 | 1.06–1.08 / 9–10 / 0.7 | 41 |

- **ε (extends §2.3).** IPT lifts the fitted ε from 6 to 9–10 for *every* QMC reference: unstrained,
  strained, and ordered at 5.8 K. Same direction as §2.3's `qmc_baseline_check()`, by a different
  method. The ε refusal stands, and a real fit at ε 9–10 is what IPT returns for physics with ε ≈ 6.
- **w0/w1 (adds a reference where §2.3 had none).** Only the strained + relaxed reference drives
  w0/w1 to 0.7. The unstrained and the ordered references do not. Pre-registered verdict: *lead
  sharpened* (entry 54). The w0/w1 refusal stands, since there is still no QMC at another true
  w0/w1. But the real fits' pile-up at 0.7 is now the IPT library's response to strained + relaxed
  physics, not to ordering or the solver alone.
- **θ (entry 55, post hoc).** The w0/w1 = 0.7 slice ends at θ 1.08° and ε 10, so the real-data
  corner is that slice's top edge. Samples above 1.08° are capped there (1.13 → 1.08, 1.21 → 1.06).
  A residual of about 0.03–0.06° remains: QMC fits sit −0.03° from their truth (§5.3), while real
  samples near 1.06° fit +0.00 to +0.03°.
- **Instrument error is ruled out as the corner's cause (entries 47–50).** Synthetic maps from the
  86 IPT cascades with the organisers' distortions at up to 3× hard keep near-hit ≥ 0.95 up to
  2× hard. At 3× hard the calibration-type distortions bring r* into the real range (median 0.63), so low real r* alone is not
  evidence of model failure. But only 3 / 44 of their wrong fits (7 %) land in the corner, against
  80 % of real fits (*corner not reproduced*).
- **Scope.** One strained calculation (0.15 %), with strain and relaxation confounded. QMC #5 differs
  from #2 in temperature and phase together. Synthetic maps from reference calculations, not proof
  that the samples are strained. §2.2's guard still holds: strain narrows the zero-bias windows, so
  it does not explain windows wider than IPT's. The finite-bias, strain-split features are where
  the strained reference's advantage sits.

---

## 3. Blind fits and verdicts (J3, J4)

**Protocol.** `fit_experiment(name)` builds a twist-free `pe` and runs C's `infer_diagnostics` twice:
with **free** axes, and with **pinned** axes (`pin_kwargs`, 0.05 ν). The pinned fit is primary.
Every fit carries `r_star` (best template correlation) and `at_bound` (D-041). C's real-data sigmas
are ignored, because they have no solver-bias term (D-037). The verdicts come from
`blind_verdicts()`. The angle comparison happens only afterwards, in `post_fit_check()`. All
numbers: `scripts/task3_live.py` → `docs/d_task3_live.json` (C @ `origin/main` 39dfa40, 86 cascades).

- **ε:** refused/biased on every panel, because the QMC bias is censored (§2.1). We report it but
  don't interpret it.
- **θ:** provisional, never supported. `kind` is *boundary-capped* (at the edge of its w0/w1 slice;
  the 0.7 slice stops at 1.08°), *axis-sensitive* (free and pinned θ differ by more than 0.02°;
  shifts in ε or w0/w1 alone don't count), or *uncalibrated-sigma*.
- **w0/w1:** refused/uncalibrated (§2.3).

### 3.1 Fits

| Panel | free (θ, ε, w0/w1) · r* | pinned (θ, ε, w0/w1) · r* | pinned V/ν | θ axis-sensitive | pinned max_p / top-3 | pinned at_bound | flags |
|---|---|---|---|---|---|---|---|
| wong2020/fig1c_low_res | (1.08, 4, 0.9) · 0.239 | (1.06, 4, 0.7) · 0.198 | 9.476 | no (Δθ 0.02) | 0.68 / th1.06·th1.04·th1.08 (w0.7, ε4: 0.68, 0.22, 0.10) | ε, w0/w1, γ_tip | – |
| wong2020/fig1c_high_res | (1.02, 5, 0.8) · 0.312 | (1.00, 4, 0.8) · 0.287 | 9.486 | no (Δθ 0.02) | 0.99 / th1.00_eps4 | θ, ε | hole side only |
| oh2021/fig1c | (1.08, 8, 0.7) · 0.366 | (1.08, 8, 0.7) · 0.319 | 12.140 | no | 1.00 / th1.08_w0.7_eps8 | w0/w1 | grid stops below 1.13° |
| choi2021natphys/fig4a | (1.06, 9, 0.7) · 0.426 | (1.06, 9, 0.7) · 0.425 | 1.285 | no | 0.91 / th1.08_w0.7_eps10 (0.91), th1.06 (0.07) | w0/w1, γ_tip | AB site, lock-in Y |
| zhang2026/fig1b | (1.00, 4, 0.7) · 0.147 | (1.00, 4, 0.7) · 0.142 | 2.224 | no | 1.00 / th1.00_w0.7_eps4 | θ, ε, w0/w1 | ν_2d shear |
| oh2021/fig1d (unvalidated) | **unfit** | **unfit** | – | – | – | – | zoom-in, 1.6 ν |

The (θ, ε) point is C's tolerance-box decode, so it can sit between top-1 cascades (choi: top-1 is
th1.08_w0.7_xi10_eps10, the decode is (1.06, 9)). oh2021/fig1d comes back as status `unfit` in both modes:
`NoFitError: no axis setting gave enough valid gate columns to score any cascade`. It is a clean
refusal, not a crash and not a fake uniform answer (D-041).

### 3.2 Verdicts

| Panel | ε | θ (kind) | w0/w1 | post-fit θ check (fit − authors) |
|---|---|---|---|---|
| wong2020/fig1c_low_res | refused: biased | provisional (uncalibrated-sigma) | refused: uncalibrated | agrees_within_tol, Δ 0.00 (authors: 1.06°) |
| wong2020/fig1c_high_res | refused: biased | provisional (boundary-capped) | refused: uncalibrated | disagrees, Δ −0.06 (authors: 1.06°) |
| oh2021/fig1c | refused: biased | provisional (boundary-capped) | refused: uncalibrated | reported_outside_grid, Δ −0.05 (authors: 1.13°) |
| choi2021natphys/fig4a | refused: biased | provisional (uncalibrated-sigma) | refused: uncalibrated | agrees_within_tol, Δ 0.00 (authors: 1.06°) |
| zhang2026/fig1b | refused: biased | provisional (boundary-capped) | refused: uncalibrated | disagrees, Δ −0.06 (authors: 1.06°) |
| oh2021/fig1d | refused: unfit (NoFitError) | refused: unfit | refused: unfit | unavailable |
| hu2025, xiao2026, yu2022 | refused: different observable | | | – |

The ε and w0/w1 columns follow from §2 and don't depend on the fit. The oh2021 status follows from
the authors' angle lying outside the grid, whatever θ the fit returns. Two of five post-fit checks
agree. The two that disagree are both at the 1.00° grid floor (boundary-capped), so the
disagreement is the grid edge talking, not a measurement.

### 3.3 Reading the fits

- **Axis sensitivity:** none. The two Wong panels move by exactly 0.02° when pinned, inside the
  padded box but on its edge. Oh, Choi and Zhang do not move.
- **Peaked but poor:** pinned `max_p` is 0.68–1.00 while `r*` is only 0.14–0.43 (a clean,
  noise-free QMC-like spectrum reaches 0.81–0.83, §5.1). C's tempering (β = 250) was tuned on pseudo-experiments.
  On real maps it turns small correlation gaps into near-certain posteriors. We never read `max_p`
  as a probability here.
- **Edges everywhere:** all 5 pinned fits report a grid parameter at its bound. θ is at a slice
  edge on Wong high_res and Zhang (1.00°) and Oh (1.08° on 0.7). w0/w1 is at its bound on 4 panels,
  ε at 4 on Wong low/high and Zhang, and γ_tip at its search bound on Wong low_res and Choi. 4 of 5
  pinned fits sit on the w0/w1 = 0.7 slice. This is the same corner pile-up B reports in
  `task1_compare.md` §4. It points to a missing ingredient in the model, not to shared parameters.
  *(A, 17 Dec)* §2.6 narrows down which ingredient. The organisers' instrument distortions do not
  produce the corner (7 % vs 80 %). IPT's bias accounts for the high ε, strain + relaxation (not
  the ordered phase) accounts for w0/w1 = 0.7, and the 0.7 slice's θ edge accounts for θ.
- **ε = 4 is not the solver bias.** Wong low_res (r* 0.198), Wong high_res and Zhang (r* 0.142) sit at
  the **lower** ε = 4 floor. §2's IPT window bias pushes ε **up**: IPT widens its windows by raising
  ε, so QMC #2 reads as ε 9–10 (§5.1) and Choi lands at ε 9. The ε = 4 fits come from elsewhere, and
  the ablation shows where:
  - On Wong low_res, the pinning region alone (|E| ≤ 10) moves ε to 10 (+6), while the outer branches
    alone (|E| > 10) keep ε = 4.
  - On Zhang, ε stays at 4 with the phonon gap hidden.
  - So the ε floor reflects outer-branch (|E| > 10 meV) and, on Zhang, phonon-gap mismatch, not the
    narrow-window bias.

---
## 4. Consistency: intra-device control and "Device A" (J2)

### 4.1 Checking the same-device premise (Oh 2021 Methods)

Oh et al. 2021, Methods (arXiv:2109.13944): *"Device B is Device A from Ref. 20"*, where Ref. 20
is Wong et al. 2020. Wong's Device A is therefore **Oh's Device B**, which the bundle does not
convert. The supplied `oh2021/fig1c` is **Oh's Device A**, a different stack.

| | wong2020 fig1c (Wong Device A = Oh Device B) | oh2021 fig1c (Oh Device A) |
|---|---|---|
| label in its own paper | "Device A" | "Device A" |
| reported angle (post-fit only) | 1.06° | 1.13° (outside the grid) |
| V per ν | 9.48 | 12.12 |
| T | ~6 K | 0.25 K |
| heterostrain | 0.1 % (from Oh 2021; Wong's meta states none) | 0.4 % |

The metadata differ in every column because these are two devices. `consistency_check()` still
runs the wong-vs-oh pairs, labelled *cross-device*. They test the organisers' premise, not
reproducibility. Our true intra-device control is **wong2020 `fig1c_low_res` vs `fig1c_high_res`**
(§4.2). Any cross-device "consistent" θ is a coincidence of two similar angles (1.06° vs 1.13°), not
evidence of a same-device fit.

The team's direct tests of the same-device question point the same way: A's pinned-window spacing
test (`log_c_ml.md` entry 46) and B's scoring of it (`log_b_features.md` B-29) both end
**INCONCLUSIVE**, with only one matchable window and no reliable second marker. So we do not claim
the maps show two different devices; we say the question cannot be settled from the spectra alone
(the distinction between Wong Device A and Oh Device A rests on Oh's Methods quote and metadata
above, not on the spectral fits).


### 4.2 Intra-device control: wong low_res vs high_res

This is the only true intra-device pair in the bundle: same device, same tip position, same figure.
high_res covers only the hole side (ν −4.29…+0.20), and IPT is exactly particle–hole symmetric.
Any θ gap between the two panels is therefore a lower bound on the fit's own systematic error. The
cross-device comparison in §4.3 is only meaningful beyond that floor.

| Pair | Δθ | θ consistent (±0.02°) | Δε | Δw0/w1 |
|---|---|---|---|---|
| wong low_res vs high_res | +0.06 (1.06 vs 1.00) | **no** | 0 (ε refused) | −0.1 (0.7 vs 0.8; w0/w1 refused) |

The floor is **0.06°, three times the scoring tolerance**. high_res is also capped at the 1.00° grid
edge, so the true gap may be larger.

### 4.3 Cross-device pairs (Wong Device A vs Oh Device A)

| Pair | Δθ | θ consistent | Δε | Δw0/w1 |
|---|---|---|---|---|
| wong low_res vs oh fig1c | −0.02 (1.06 vs 1.08) | yes (±0.02°) | −4 (ε refused: uninformative) | 0 |
| wong high_res vs oh fig1c | −0.08 (1.00 vs 1.08) | no (±0.02°) | −4 (ε refused: uninformative) | +0.1 |

Interpretation rule, fixed before seeing results: the cross-device pairs count as *consistent in θ*
only if their |Δθ| is at most the intra-device |Δθ| plus 0.02°. ε and w0/w1 agreements are
reported but carry no weight, since both are refused.

**Conclusion.** The rule threshold is 0.06 + 0.02 = 0.08°. Both cross-device pairs pass, one with
0.02° and one exactly at 0.08°. But a test whose floor (0.06°) is close to the authors' own angle
difference (1.13 − 1.06 = 0.07°) has no power to tell two devices apart. "Consistent" here means
"not resolvable", not "same device". On the extended 92-cascade library Oh moves to 1.16° (§6).
That puts Wong low_res vs Oh at Δθ = 0.10° > 0.08°, so the pair flips to inconsistent. The verdict
depends on where the grid stops, which is one more reason not to read anything into it. J2 verdict:
**refused: imprecise**. The intra-device floor is larger than the effect being tested.

---

## 5. Feature attribution and posterior-predictive overlays (J1)

### 5.1 Which features drive the fit

**C's J1 result (Michael, quoted as written; method and controls recorded in `decisions.md` D-042; `docs/c_j1_ablation.csv`, `docs/c_qmc_strain_j1.csv`,
`docs/c_b_box_ablation.csv`, every count re-checked against the CSVs on this branch):**

> J1: which features drive the fit. The matcher scores whole maps by correlation, so we test which
> pixels it relies on. Energy bands (docs/c_j1_ablation.csv: 5 real panels, Wong 1c low-res, Wong
> 3a, Oh, Choi and Zhang; full bias range; axes fixed at the full-map fit): fitting only
> |E| ≤ 10 mV changes the top-1 cascade on 5/5 panels, while fitting only |E| > 10 mV keeps it on
> 3/5. The fit's decision comes mainly from the outer energies. The low-|E| region and the ±22 mV
> band are where theory and data agree worst: hiding the ±22 mV band raises r* on 4/5 panels. On
> the same panels, strained QMC matches the |E| ≤ 10 mV band better than the best IPT cascade in
> 8/10 cases (docs/c_qmc_strain_j1.csv; not like-for-like, see §2 and the QMC caveat below). B's
> detected features (docs/c_b_box_ablation.csv: 5 panels, Wong 1c low- and high-res, Wong 3a, Oh
> under two cleanings, Choi; ±40 mV; axes fixed at C's pinned fits; boxes from b/features @
> e9e46ba): hiding the pinned windows never changes the top-1 (0/6). Compared with 5 same-size
> contiguous blocks from the same energy rows outside all B boxes, the window effect is
> inconsistent: above the controls on two Wong panels, inside or below them on Oh (depending on
> cleaning) and Choi. Control pools are small (1.0–1.8× the hidden size), so the spread is a range,
> not an error bar. For resets and far branches (exploratory), the top-1 changes in 2/12 runs, both
> on Wong high-res. There a random same-size block also changes it (1/5), so this reflects a
> fragile map, not feature importance. No single detected feature class drives the fit; the
> outer-energy band does.

Our tables below are a cross-check on a subset. They cover the 4 main panels (Michael's 5 without
wong2020/fig3a, which is Device B), on C's common canonical grid (±58 meV). Each mask is run in
two arms: **refit** (pinned axes re-fitted under the mask, primary) and **fixed** (axes held at the
full-map pinned fit, like Michael's). The refit arm shows whether the axes move to compensate. The
counts agree with Michael's in the fixed arm, |E| ≤ 10: top-1 changes on all 4 of our panels.

C doesn't match on B's feature vector. C's `infer_diagnostics` scores each cascade by 2D pixel
correlation between the measured map and the rendered cascade. It can exclude pixels with a mask
(`pixel_mask`, true exclusion; the older `bias_mask` only reweights). Attribution therefore has
two parts:

- **(a) Feature comparison.** B's `prepare_real` + `features()` (pinned windows, resets, branch
  energies) on the real map vs on the forward-rendered best-fit IPT cascade. The extraction is
  identical to `task1_compare.md` (`b_fit_residuals.data_map / residuals`, matching within 0.3 ν).
  Real ν comes from C's pinned `AxisFit`, columns de-shifted by de0 + γ_tip·ν (*fitted*), or from
  the authors' calibration (*authors*).
- **(b) Energy-window ablations.** The pinned-axis fit is re-run with parts of the energy axis
  excluded: pinning region only (|E| ≤ 10 meV), branches only (|E| > 10 meV), and on zhang2026 its
  ±22 mV phonon gap hidden (|E| > 22 meV). Two arms: axes refit (primary), and axes fixed at the
  full-map fit (template attribution only).

(a) Features, real vs best-fit IPT (median pinned-window width; data − IPT over matched pairs):

| Panel (best fit) | pinned windows: fitted axes | pinned windows: authors' axes | resets matched (data/IPT), shift | branch energies at matched resets (top / bottom) |
|---|---|---|---|---|
| wong2020/fig1c_low_res (th1.06_w0.7_eps4) | 2 found, 3.1 and 2.5 ν wide (median 2.8 ν: unusable); 1/2 matched | 0.69 vs 0.58; Δ −0.32 (3 matched) | fitted 0/1; authors 1/2, −0.28 | authors: +20 / −20 mV (one reset) |
| oh2021/fig1c (th1.08_w0.7_eps8) | 0.33 vs 0.32; Δ −0.70 (3 matched) | **1.02 vs 0.32; Δ +0.94** (3 matched) | fitted 1/3, −0.08; authors 2/3, −0.10 | fitted −5 / −13 mV; authors +4 / −11 mV |
| choi2021natphys/fig4a (th1.08_w0.7_eps10) | 0.22 vs 0.32; Δ −0.05 | 0.65 vs 0.32; Δ +0.46 | fitted 0/2; authors 1/3, +0.23 | authors −4 / +10 mV |
| zhang2026/fig1b (th1.00_w0.7_eps4) | none found | none found | 1/1, +0.07 (the ν ≈ 0 reset) | +5 / +2 mV |

Reading (a), consistent with `task1_compare.md`:
- **Oh 2021 is the one firm window result.** On the authors' axes the real windows are 3× wider
  than the best fit's (+0.94, the same number as B-17/B-19). It survives the extended grid too: Oh
  vs its 92-library best fit th1.16_xi10_eps8 gives +0.83. B's window result is firm for Oh 2021
  only, and so is ours.
- **The axis fit can absorb it.** On C's fitted axes the same Oh windows shrink to 0.33 ν and the
  matched difference turns negative (−0.70). Two axis terms do this:
  - c_nl = 0.18 V/ν² warps the gate axis, re-spacing the fillings where the windows sit.
  - γ_tip = −2.3 meV/ν tilts the energy axis (E = bias − de0 − γ_tip·ν). That pushes Oh's flat
    pinned bands out of B's |E| ≤ 5 meV window strip, so the detector loses them or chops them
    into shorter pieces.

  The 5-axis nuisance model can explain away the very feature J1 asks about. Window widths should be read on the authors' axes,
  and the fit should not be credited with reproducing them.
- **Resets: only ν ≈ 0 is shared.** Every matched reset sits within 0.3 ν of IPT (0.07–0.28). The
  real maps give 1–3 resets vs 5–7 in IPT (B-13 limitation), so this is thin. Branch energies
  differ by 4–20 mV on single resets: no claim.

(b) Energy-window ablations, pinned axes refit (Δ vs the full-map pinned fit; *fixed* = axes held):

| Panel | mask (kept) | Δθ | Δε | Δr* | Δmax_p | top-1 changes? | fixed arm: Δθ / Δε |
|---|---|---|---|---|---|---|---|
| wong2020/fig1c_low_res | \|E\| ≤ 10 | −0.04 | +6 | +0.02 | −0.19 | yes → th1.02_w0.7_eps10 | 0.00 / +3 |
| | \|E\| > 10 | 0.00 | 0 | +0.21 | +0.11 | no | 0.00 / 0 |
| oh2021/fig1c | \|E\| ≤ 10 | −0.02 | −1 | −0.15 | −0.31 | yes → th1.06_w0.7_eps8 | −0.02 / −3 |
| | \|E\| > 10 | 0.00 | 0 | +0.21 | −0.04 | no | 0.00 / 0 |
| choi2021natphys/fig4a | \|E\| ≤ 10 | 0.00 | −2 | −0.24 | −0.22 | yes → th1.08_w0.7_eps6 | 0.00 / 0 |
| | \|E\| > 10 | 0.00 | 0 | +0.12 | −0.59 | yes → th1.04_w0.7_eps10 | 0.00 / +1 |
| zhang2026/fig1b | \|E\| ≤ 10 | +0.06 | +1 (w0/w1 → 0.9) | −0.01 | −0.04 | yes → th1.04_w0.9_eps4 | +0.08 / +5 |
| | \|E\| > 10 | +0.04 | 0 | +0.29 | −0.08 | yes → th1.04_w0.7_eps4 | +0.02 / 0 |
| | \|E\| > 22 (phonon gap hidden) | +0.04 | 0 | +0.31 | −0.34 | yes → th1.04_w0.7_eps4 | +0.10 / +1 |

Δr* compares correlations over different pixel sets, so read its sign, not its size.

Reading (b):
- **θ is carried by the branches, not the pinning region.** Keeping only |E| > 10 meV leaves θ,
  ε and the top-1 cascade unchanged on Wong and Oh (Choi: θ and ε unchanged). Keeping only the
  pinning region moves ε by 1–6 and flips the top-1 cascade on every panel. On Wong low_res and Oh
  it also moves θ by 0.02–0.04°. The pre-registered expectation ("width-driven fits are fragile")
  holds in the sense that the pinning region alone is fragile. The full-map fit does not lean on it.
- **r* rises when the pinning region is removed** (+0.12 to +0.31 on all four). The |E| ≤ 10 meV
  band is where IPT matches the data worst. That is the same region where §2 shows solver and
  strain bias and where (a) finds Oh's windows 3× too wide.
- **Zhang is unstable under every mask** (Δθ +0.04 to +0.10, top-1 always changes). Hiding the
  ±22 mV phonon gap gives the largest r* gain (+0.31). The phonon-assisted gap is the dominant
  misfit on that panel, which is why its θ (1.00°, grid floor) carries no weight.

**QMC templates on the real maps** (C's `docs/c_qmc_strain_j1.csv`, quoted, not re-computed):
**strained QMC beats unstrained QMC on the strained maps.** On the full map with fixed IPT axes,
the gain is r 0.626 vs 0.397 on wong2020/fig3a (0.2 % strain), 0.225 vs 0.098 on oh2021/fig1c
(0.4 %), and 0.065 vs −0.024 on wong2020/fig1c_low_res (0.1 %). Choi gains too (+0.10; strain not
stated). Zhang does not (both correlations negative). Strained QMC also tops the best IPT cascade on
wong2020/fig3a (0.626 vs 0.507). **Caveat: that comparison is not like-for-like.** The QMC and IPT
templates go through different template processing and fit settings, and the same comparison gave
Sam 0.48 vs Michael 0.64 under different settings. On Oh, strained QMC (0.225) stays below the best
IPT cascade (0.316).

**QMC #2 through C's matcher** (§2.3 used the kit's Baseline). QMC #2 is rendered cleanly as the f
channel and fitted by `infer_diagnostics`. Truth is (1.05°, 6, 0.8). Free fit: (1.02, 9, 0.9),
r* 0.825, top-1 th1.00_w0.9_eps8 (0.80). Pinned: (1.02, 10, 0.9), r* 0.806, P(ε ≥ 9) = 0.996.
C's matcher shows **the same ε bias as Baseline** (Baseline: th1.04_eps10). It also pulls w0/w1 to
0.9 and θ 0.03° low, outside the tolerance box. So even an ideal, noise-free QMC-like spectrum
misses the θ box with C's matcher. That supports keeping θ at *provisional* on real data.

### 5.2 Posterior-predictive overlays

`figures/task3/ppc_real_vs_ipt.png` (Plot 2, `scripts/task3_figures.py`): for the 4 main panels,
the real map on the fitted pinned axes (top) sits next to the rendered best-fit cascade (middle).
Both are cleaned by `prepare_real`, with B's pinned windows (bars at E = 0) and resets (dashed)
overlaid. Row-2 titles give the window-width difference on both the fitted and the authors' axes.
The bottom strip is the ablation of (b).

![Plot 2](figures/task3/ppc_real_vs_ipt.png)

What the overlay shows:
- IPT draws 6–8 short pinned windows with a reset at every integer. The real maps show 2–4 long
  ones and 1–3 resets.
- The dispersing branches (|E| ≈ 10–40 meV) are what the templates line up with. That matches the
  ablation result.
- On Zhang the phonon gap and the ν_2d shear leave no pinned window for B's detector at all.

`figures/task3/verdicts_consistency_offgrid.png` (Plot 3) summarises §§3–4 and §6. It shows
free → pinned arrows, the blind verdicts, the authors' angles in a separate post-hoc strip, Oh's
86 → 92 shift, and the intra- vs cross-device |Δθ|, including the 92-cascade Wong–Oh pair that
crosses the rule line.

![Plot 3](figures/task3/verdicts_consistency_offgrid.png)

### 5.3 Summary

- **J1 (features).** Fits are carried by branch energies at |E| > 10 meV. The pinning region alone
  flips the top-1 cascade on every panel. Pinned windows are wider than IPT's firmly for Oh 2021
  only (+0.94 on authors' axes, +0.83 against the 92-library fit). C's axis nuisance can absorb that
  width. Resets agree only at ν ≈ 0.
- **J2 (consistency).** The bundled Oh panel is a different stack (§4.1). The intra-device floor is
  0.06°, about the size of the effect, so cross-device "consistency" has no power.
- **J3 (solver bias).** ε is refused as biased on every panel (§2). C's matcher reproduces the
  Baseline's ε pile-up on QMC #2. θ inherits a −0.03° matcher offset on QMC-like spectra.
- **J4 (reproducibility).** One command (`scripts/task3_live.py`) regenerates every number in
  §§3–6 from the spectra. Blind verdicts never see the authors' angle. The 92-cascade library is
  rebuilt from `scripts/build_offgrid_params.py` + `vendor/tbg-ipt` (worklog §12).

| Parameter | Verdict | Why |
|---|---|---|
| θ | provisional | uncalibrated on real data; edge-capped on 3/5; intra-device floor 0.06°; matcher −0.03° on QMC #2 |
| ε | refused: biased | IPT vs QMC censored (§2.1); C's matcher pushes QMC #2 to ε 9–10; *(A, 17 Dec)* also QMC #3 and #5, 120/120 each (§2.6) |
| w0/w1 | refused: uncalibrated | no QMC at other w0/w1; 4/5 fits at the 0.7 edge; QMC #2 → 0.9; *(A, 17 Dec)* the 0.7 pile-up matches strained + relaxed QMC (120/120), not unstrained or ordered (0/120 each) (§2.6) |
| Device-A consistency | refused: imprecise | floor 0.06° ≈ the 0.07° effect; flips with grid extent |
| oh2021/fig1d | refused: unfit | NoFitError (1.6 ν zoom-in) |

---

## 6. Stretch goal: off-grid θ = 1.12–1.16° and Oh 2021 (D-040, D-041)

Oh's reported 1.13° lies outside the shipped grid (1.00–1.10°). We ran six 11.6 K IPT sweeps at
θ = 1.12/1.14/1.16°, ε = 6/8 (w0/w1 0.8, ξ 10 nm, Călugăru table rows, worklog §12). We packed
them with the organisers' `export_hf.export_grid` and added them to C's matcher via
`load_extra_npz` / `CascadeMatcher(extra_cascades=...)`, giving 92 cascades.

**Sweeps** (`runs/th1.1*_T11.6`; ν 0..4.0 step 0.1, `--maxit 200`, then `fill.py`):

| cascade | converged | ν range | max Δν | not converged after fill |
|---|---|---|---|---|
| th1.12_xi10_eps6 | 39 | 0–3.8 | 0.10 | 3.9, 4.0 (2.8 filled from right) |
| th1.12_xi10_eps8 | 40 | 0–3.9 | 0.10 | 4.0 |
| th1.14_xi10_eps6 | 38 | 0–3.8 | **0.20** | **1.7** ("still not converged"), 3.9, 4.0 |
| th1.14_xi10_eps8 | 39 | 0–3.8 | 0.10 | 3.9 (no file), 4.0 |
| th1.16_xi10_eps6 | 36 | 0–3.6 | **0.20** | **1.7**, 3.7–4.0 |
| th1.16_xi10_eps8 | 37 | 0–3.6 | 0.10 | 3.7–4.0 |

`fill.py` did **not** resolve ν = 1.70 at θ 1.14/1.16, ε 6: both are reset points. Every cascade
has max Δν ≤ 0.20, within C's 0.251 gap allowance for extra cascades, and covers ν ≤ 3.6+. The
first queue hit a full disk at θ 1.14 ε 6, ν 0.6 (`ENOSPC`). The resumed queue had a 2 GB guard,
and all 245 files load without error.

**Cross-machine diff** (ours vs Sam's independent th1.12_xi10_eps8.npz):

| check | result |
|---|---|
| `params_json` | identical as JSON; the strings differ only by one trailing newline |
| `nu` | same 40 points (0–3.9); max raw difference 1.1e-4 |
| `w`, `T_K`, `solver` | identical |
| max \|ΔA_f\| | 2.27 = **70.7 % of peak** (3.21), at ν = 1.70, E = −2.0 meV |
| max \|ΔA_c\| | 0.037 = 26.5 % of peak, at ν = 1.70 |
| excluding ν = 1.70 and 3.90 (38 points) | max \|ΔA_f\| 0.10 % of peak, \|ΔA_c\| 0.08 %, \|Δμ\| 3.7e-3 meV |
| `pinned_windows` (4 meV) | identical: [0.35, 0.75], [1.35, 1.75], [2.35, 2.75], [2.95, 3.85] |

**Pre-registered cross-machine verdict: PARTIAL** (Sam, `log_c_ml.md` entries 42-43). PASS
required max|ΔA_f| ≤ 1 % of peak at every common filling. 38/40 fillings agree within ≤ 0.1 %; the
2 reset-edge points (ν = 1.70, next to the 1.75 reset, and ν = 3.90, the last point) differ. There
the iteration lands on one of competing solutions (the hysteresis `fill.py` documents).

**Same-machine multistability test** (Sam, entry 43). Re-running ν = 1.70 twice on Sam's own
machine, with the same seed and parameter file (4 and 8 threads), gave solutions 84 % and 11 % of
peak away from his original run. The ν = 1.70 outlier is therefore solver multistability, not
machine dependence. The pinned windows survive, and reset positions inherit a one-grid-step
(±0.1 ν) solver ambiguity. Oh puts ~0 weight on 1.12° (below), so any ν ≈ 1.7 ambiguity in that
cascade does not affect the Oh conclusion.

**86 vs 92 cascades** (pinned = 0.05 ν pins; `docs/d_task3_live.json` → `offgrid`):

| panel | mode | 86: (θ, ε, w0/w1) · r* · max_p | 92: (θ, ε, w0/w1) · r* · max_p | 92 at_bound | off-grid posterior mass |
|---|---|---|---|---|---|
| oh2021/fig1c | free | (1.08, 8, 0.7) · 0.366 · 0.99 | **(1.16, 8, 0.8)** · 0.360 · 0.95 | θ | 0.955 |
| oh2021/fig1c | pinned | (1.08, 8, 0.7) · 0.319 · 1.00 | **(1.16, 8, 0.8)** · 0.322 · 1.00 | θ | 0.998 |
| wong2020/fig1c_low_res | free | (1.08, 4, 0.9) · 0.239 · 0.98 | unchanged | ε, w0/w1, dv_per_nu | 0.000 |
| wong2020/fig1c_low_res | pinned | (1.06, 4, 0.7) · 0.198 · 0.68 | (1.06, 4, 0.7) · 0.198 · **0.52** | ε, w0/w1, γ_tip | 0.240 |
| choi2021natphys/fig4a | free / pinned | (1.06, 9, 0.7) · 0.426 / 0.425 | identical (posterior unchanged) | w0/w1 / w0/w1, γ_tip | 0.000 |

Oh top-3 on 92 (pinned): th1.16_xi10_eps8 0.997, th1.08_w0.7_eps8 0.002, th1.14_xi10_eps8 0.001.
On the Oh free fit, the 92-cascade library **lowers** r* (0.366 → 0.360) even though 0.95 of the
posterior moves to 1.16°. Adding templates cannot lower the true maximum correlation. The drop is
search noise from C's axis optimiser:
- `r_star` is the best correlation among the axis settings actually visited, not a global maximum.
- Those settings come from Powell refinement capped at 160 evaluations from up to 3 starts.
- The objective is the best correlation over the whole library, so adding 6 cascades changes the
  coarse ranking and the Powell path. The free search follows a different trajectory and stops at a
  slightly worse axis setting.

The 0.006 gap is optimiser noise, not evidence against the extras. It also means the posterior jump
to 1.16° is not driven by a better match: the best r* on 92 cascades is no higher than on 86.

**Is the jump to 1.16° real? Edge checks** (pinned):

| library | full map | \|ν\| ≤ 3.5 only (1.16 sweeps stop at 3.6) |
|---|---|---|
| 86 | th1.08_w0.7_eps8, r* 0.319 | th1.08_w0.7_eps8 (0.78), r* 0.280 |
| 92 | th1.16_eps8 (0.997), r* 0.322 | th1.16_eps8 (0.997), r* 0.286 |
| 90 (no 1.16) | th1.08_w0.7_eps8 (0.985), th1.14_eps8 0.014 | th1.08_w0.7_eps8 (0.90), th1.14_eps8 0.10 |
| 88 (1.12 only) | th1.08_w0.7_eps8, 1.12 gets ~0 | same |

**Result.**
- The extended grid does **not** localise Oh at 1.13°. The fit jumps to the *new* edge (1.16°,
  `at_bound = θ`) for an r* gain of only +0.003.
- The jump is not an artefact of the shorter 1.16 sweep: it survives the |ν| ≤ 3.5 mask.
- But it is not a bracket either. 1.12° gets no weight, 1.14° at most 0.10, and removing 1.16°
  sends the fit straight back to th1.08_w0.7_eps8.
- This is edge-seeking: a misspecified model drifting to whatever boundary the library has.
- ε stays at 8, but the extras exist only at w0/w1 = 0.8 and ε 6/8, so the w0/w1 change
  (0.7 → 0.8) is forced by the library.
- The 86 → 92 comparison therefore changes θ **and** w0/w1 together: th1.08_w0.7_eps8 → th1.16_xi10_eps8.
  It is not a θ-only move. The +0.08° shift cannot be read as "θ prefers 1.16° at fixed w0/w1". On
  the 0.8 slice alone the shipped grid stops at 1.10°, so a θ-only comparison would need w0/w1 = 0.7
  sweeps at 1.12–1.16°, which we did not run (D-040, D-041 *If wrong*).

**Summary.** Spectral matching does not localise Oh A: extending the grid moves the best match to
the new edge (1.16°), and removing that edge sends it back to 1.08°. 1.13° is neither confirmed
nor ruled out by matching; independent θ has to come from gate calibration (e.g. Sam's same-device
lever-arm route gave 1.191 ± 0.025° on Wong's 1.21° map where matching returned 1.02°;
`log_c_ml.md`, real-sample table).

**Verdict for Oh θ: provisional (boundary-capped), unchanged.**
- The 92-fit θ = 1.16° differs from the authors' 1.13° by +0.03°, outside the 0.02° box.
- `post_fit_check` still labels it `reported_outside_grid`, because it uses the shipped grid
  (1.00–1.10°). On the 92 library it would read *disagrees*.
- B's Oh window result survives: +0.83 against th1.16_eps8 on the authors' axes.

**In-grid controls do not drift.** On Wong low_res and Choi, θ, ε and the top-1 cascade are
identical on 86 and 92 in both modes. Choi's posterior is unchanged. Wong's pinned posterior leaks
0.24 to the extras (0.21 on th1.16_eps6), lowering max_p from 0.68 to 0.52 without moving the point
estimate. This is one more sign that the real-data posterior is not a calibrated probability.

Caveats: the extras use C's 0.251 ν gap allowance (shipped cascades 0.151). They cover only
w0/w1 0.8 and ε 6/8, at 11.6 K, with no strain (Oh: 0.4 %).

## 7. Self-audit and failure modes

- **Overconfident posteriors.** max_p 0.68–1.00 at r* 0.14–0.43, and 0.24 of Wong's mass moves to
  cascades that don't change its answer. The posterior temperature is a synthetic-data calibration.
  We ignore C's sigmas (D-037) and never quote max_p as a probability.
- **Edge-seeking, not localisation.** Every real fit has a parameter at a library bound. Extending
  the library moves Oh to the new edge (1.16°) for Δr* = +0.003. Fits pile into the w0/w1 0.7 / ε
  edge corner. This reads as model misspecification (no strain, no ordered phase, 11.6 K, IPT
  bias), not as information about the samples. *(A, 17 Dec)* §2.6 tests three of these. Instrument
  distortions are ruled out as the corner's source, IPT bias accounts for ε, and strain + relaxation
  (not the ordered phase) accounts for w0/w1. Caveat: one strained calculation, and synthetic maps.
- **Low r\* alone proves nothing.** Calibration-type distortions at 3× hard bring synthetic r\* down
  to a median of 0.63, inside the real range (0.09–0.65; §2.6, entries 47–48), so low r\* on its
  own should not be read as theory failing.
- **The axis nuisance can eat the signal.** On Oh the fitted c_nl / γ_tip turn a +0.94 window-width
  excess (authors' axes) into −0.70. γ_tip is at its bound on 3 fits (free or pinned). Feature statements are made
  on authors' axes. Fit quality is not evidence the model reproduces the windows.
- **No power where J2 needs it.** The intra-device floor (0.06°) equals the cross-device effect
  (0.07°), and the cross-device verdict flips when the grid is extended. J2 is refused as imprecise.
- **Solver and pipeline limits we hit.**
  - Reset-edge points are multistable: the cross-machine diff is 70 % of peak at ν = 1.70 (verdict
    PARTIAL), Sam's same-machine re-runs differ by 84 % and 11 %, and ν = 1.70 stays unconverged on
    two of our sweeps.
  - One queue died on a full disk and was resumed with a guard.
  - oh2021/fig1d raises NoFitError, now caught as `unfit`.
  - Zhang's phonon gap dominates its fit.
  - ε is refused everywhere.

## References and data licences

**Theory and solver**
- tbg-ipt solver: `omniscale-ai/tbg-ipt` (pinned clone in `vendor/`, never committed; D-014).
- THF model and DMFT: G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024). CT-QMC reference
  spectra (`theory/qmc/`) as provided by L. Crippa.
- QMC `cascade_plot_1` (8-band model, Madrid group): A. Datta et al., Nat. Commun. 14, 5036 (2023).
- THF parameters: D. Călugăru et al., arXiv:2303.03429 (tables used for the grid and D-040).
- IPT vs QMC μ(ν): D. Călugăru et al., arXiv:2509.18256.

**Experimental data (CC BY 4.0)**
- D. Wong et al., Nature 582, 198 (2020).
- M. Oh et al., Nature 600, 240 (2021).
- Y. Choi et al., Nat. Phys. 17, 1375 (2021).
- Q. Hu et al., Nat. Commun. 16, 9516 (2025).
- Z. Zhang et al., Nat. Commun. 17, 9785 (2026).

**Experimental data shared for the hackathon only (no open licence)**
- J. Xiao et al. (S. Ilani group), Nature 653, 68 (2026); U. Zondiner et al., Nature 582, 203 (2020).
- J. Yu et al. (B. E. Feldman group, Stanford), Nature Physics 18, 825 (2022).
- We thank the authors for sharing these files. They are used under the written permission given to
  the MIC Hackathon 3 participants and are **never committed to this repository**. All data are read
  from the Hugging Face cache (`data/`, `*.npz` gitignored).

Licence terms as stated in each dataset's `meta.json` and the `omniscale-ai/cascade-hunters` README.
