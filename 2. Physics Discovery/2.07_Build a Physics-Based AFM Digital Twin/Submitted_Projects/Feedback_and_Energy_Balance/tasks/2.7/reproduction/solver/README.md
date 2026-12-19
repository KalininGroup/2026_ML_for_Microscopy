# AFM digital twin, contact and tapping mode (task 2.7, simulation only)

**Everything here is simulation. Nothing was tested on a real instrument. The twin does not diagnose scans: two diagnosis tests failed (below).**

**Written checks: 20 of 25 met, 5 missed (T4, C6, A3, A5, A6). It was 19 of 25 at first; the energy check passed only after a later fix of the simulator, limits unchanged** (see the energy fix below).

## What this is

`afm_twin/` is a runnable Python twin of an atomic force microscope in two modes, with a small API, an offline page with a live force needle, and written checks.

- **Contact mode:** Hertz contact with adhesion, cantilever deflection lag, deflection noise, z-piezo (second order) with electronic delay, PI feedback, sphere-and-cone tip shape, thermal drift in x, y and z.
- **Tapping mode:** driven cantilever (point mass, first mode), van der Waals attraction plus Hertz/DMT repulsion with optional contact viscosity, lock-in amplitude and phase, PI amplitude feedback, height, amplitude, phase and peak-force images, the same drift and tip shape.

## One entry command

```sh
uv run reproduce.py            # about 2 minutes. Or: python3 reproduce.py  (needs numpy, scipy, matplotlib)
uv run reproduce.py --page     # also rebuilds page/afm_twin.html, adds about 6 minutes (the 8 stored tapping images)
```

It compiles the C kernels, runs the unit tests, the known-answer checks, the post-hoc follow-ups, the trends against formulas, the comparison with published results and the figures, then prints a pass/fail table (failures stay in it) and a SHA-256 of all numbers (`results/results.sha256`, identical on a second run). Results go to `results/`.

**C compiler:** the kernels (`afm_twin/c/*.c`) are compiled on first use with `$CC`, `cc`, `clang` or `gcc` into `afm_twin/_build/` (or a temporary folder). Nothing is downloaded. The compiled files appear on disk after the first run but are git-ignored and never committed or exported. Without a compiler, contact mode falls back to a slow pure-Python kernel (same equations, coarser time step, within a few percent on small scans: `tests/test_package.py`); tapping mode stops with a message that says what to install (macOS `xcode-select --install`, Debian/Ubuntu `sudo apt install build-essential`). `AFM_TWIN_BACKEND=python` forces the fallback. Windows is not supported.

## API (all constructors, channels)

```python
from afm_twin import Sample, Tip, Material, Cantilever, Instrument, Drift, Contact, Tapping, scan, contact_stability_limit
res = scan(Sample.particles(seed=1), Tip(radius_nm=10), Material(E_star=1.0), Contact(setpoint_nN=2.0, speed_nm_s=2000, gain_per_s=3000))
```
| Call | Arguments (defaults) |
|---|---|
| `Sample.flat / ramp / step` | `flat(L=500, ds=4)`, `ramp(slope=0.05, L=500, ds=4)`, `step(height_nm=8, L=500, x_edge=None, ds=4)` (nm) |
| `Sample.grating / particles` | `grating(period_nm=100, height_nm=8, L=500, ds=4)`, `particles(seed=1, size_nm=600, n=40, r_range=(10,30), roughness=0.4, ds=4)` |
| `Tip` | `Tip(radius_nm=10, hamaker=0.07, a0_nm=0.3)`; hamaker in nN nm (7e-20 J = 0.07), used by tapping |
| `Material` | `Material(E_star=1.0, adhesion_nN=0, eta=0)`; E* in GPa; adhesion: contact mode; eta (nN us/nm^2): tapping viscosity |
| `Cantilever` | `Cantilever(k=0.3, f0_kHz=70, Q=120, A0_nm=20)`; k in N/m; f0, Q, A0 matter in tapping only |
| `Instrument` | `Instrument(fz_kHz=3, zeta=0.5, delay_us=50, deflection_tau_us=8, noise=0.03, z_noise=0.02)`; noise in nm (contact deflection noise; tapping detector noise); z_noise on the recorded height |
| `Drift` | `Drift(vx=0, vy=0, vz=0, tau_s=0, t0_s=0)` nm/s; optional exponential decay (tau_s) after waiting t0_s |
| `Contact` | `Contact(setpoint_nN=2, speed_nm_s=3000, gain_per_s=3000, kp_ratio=30e-6, cantilever=None (k 0.3), nx=64, ny=16, seed=1)` |
| `Tapping` | `Tapping(setpoint_ratio=0.8, speed_nm_s=3000, gain_per_s=2000, kp_ratio=0, cantilever=None (k 3), nx=48, ny=8, seed=1, dt_per_period=256, tau_lp_periods=10, noise_nm=None)`; noise_nm None = `Instrument.noise` |
| `scan` | `scan(sample, tip, material, settings, instrument=None, drift=None, seed=None)` returns `Result` |
| `contact_stability_limit` | `(tip, material, contact_settings, instrument=None)` returns (gain limit in 1/s, ringing frequency in Hz) |
| Result, both modes | `height_trace`, `height_retrace` (nm), `force_peak_trace`, `force_peak_retrace` (nN per pixel), `peak_force` (nN), `truth` (nm), `height_error_rms()`, `nx`, `ny`, `L`, `speed` |
| Result, contact | `error_trace`, `error_retrace` (deflection error, nm), `setpoint_nN` |
| Result, tapping | `amplitude_trace`, `amplitude_retrace` (nm), `phase_trace`, `phase_retrace` (rad, 90 deg = free), `setpoint_amplitude` |
| Low level | `afm_twin.tapping.steady / sweep_zc / Cantilever` (approach curves, resonance), `afm_twin.contact.scan` |
| Rules | `ny <= nx` (ny lines are sampled from an nx-line frame, line time = nx/ny x 2L/v; else ValueError); tapping that cannot engage raises RuntimeError |

**Energy conservation.** At the first scoring the default `dt_per_period=256` did not pass the tapping energy check (0.0126 against the limit 0.001 nN nm; stored in `results/before_energy_fix/`). After the later fix of the tapping kernel (see "Energy fix" below) the default 256 gives 0.000014 and passes; the default was not changed. For **stiff samples** (E* about 50 GPa) a smaller time step is advised: `Tapping(dt_per_period=512)` or 1024 (independent check below: 3.6e-4 nN nm per cycle at 256, 9.0e-5 at 512, 1.7e-5 at 1024; four times as many steps per period at 1024, so a scan is slower).

Units: nm, nN, N/m, GPa, seconds. `Kp = gain_per_s x kp_ratio` (dimensionless) in both modes. See `notebooks/01_afm_twin_cause_and_effect.ipynb` (executed, five examples) and `afm_twin/core.py`.

## Page

`page/afm_twin.html` (single file, no network): sliders with a short explanation each, three presets (good scan, gain too high, blunt tip), 64 x 64 image with colour bar in nm, trace/retrace line next to the true surface, and a needle that follows the peak force of the pixel being scanned and turns red over a limit. **Contact tab: live physics in the page** (a line-by-line JavaScript port of the Python kernel; about 100 ms per frame). **Tapping tab: 8 stored images** from the Python twin (4 setpoints x 2 speeds), not live. Agreement test (`page/page_agreement.py`, needs node): page physics against Python on the same embedded surface with noise off, 7 settings, worst difference 8e-14 of the image rms and 4e-16 in peak force. This checks the port, not the physics. With noise on, the page uses its own random generator (same size, different values). Looked at in headless Chromium for both tabs and all presets.

## Results (written criteria, 25 items: 20 of 25 met, 5 missed (T4, C6, A3, A5, A6); it was 19 of 25 at first, the energy check passed only after a later fix of the simulator, limits unchanged)

Criteria and predictions were written before each run (`diagnosis/PLAN2.md`). Numbers are bounds rounded **up**. Full table: `results/summary_pass_fail.json`; before/after the review fixes: `results/before_after.json`; before/after the energy fix: `results/before_after_energy_fix.json`; the first scoring (19 pass, 6 fail) is kept in `results/before_review_fixes/` and `results/before_energy_fix/`.

| Item | Prediction or criterion | Result |
|---|---|---|
| Contact lag error | slope x speed / gain | within 3e-7 (18 runs, soft and hard sample) |
| Tapping amplitude lag | same formula | within 4e-5 |
| Loop stability limit | Nyquist formula, 7 stiffnesses, 5 loads | simulated within 2 % |
| Edge width vs tip radius | sphere profile | contact 3 %, tapping 27 % (limit 30 %) |
| Drift | z ramp = rate x time | contact 2e-14, tapping 3e-6 |
| Cantilever ring-up | 2Q/omega0 | within 4e-5 |
| Tapping free resonance, phase far from surface, mean force = k mean(x), time step | formulas | pass |
| **Energy balance (tapping)** | no loss: dissipated energy < 0.001 nN nm | **First scoring: FAIL** at the default 256 steps per period (0.0126; post hoc 0.0037 at 512, 0.0009 at 1024, 0.0002 at 2048 with the old kernel). **Met after the energy fix of the kernel** (limit unchanged): 0.000014 at 256 (`results/checks_energy_posthoc.json`). The phase relation held to 0.0011 before and 0.00015 after |
| **Two branches (tapping)** | 95 % of points agree attractive/repulsive | **FAIL** 94.3 %. The 6 misses touch the surface with a net attractive force; post hoc a force-based rule agrees on 106 of 106. Hysteresis at A0 = 5 nm predicted above 0.2 A0: **FAIL** (0.145) |
| **Gain on a synthetic particle surface** (`Sample.particles(seed=5)`, simulated) | log-log slope -1.3 to -0.7 | **FAIL** (-0.42; tip-shape floor) |
| **Tapping peak force vs setpoint** | rises monotonically | **FAIL** (rises, then plateaus at 3.71 nN) |
| **Tapping phase vs stiffness** | phase falls | **FAIL**, wrong prediction: with no loss the energy balance fixes sin(phase) = A/A0 |
| **Tapping peak force vs adhesion** | rises | **FAIL**: above 0.15 nN nm the 0.8 setpoint is held on the attractive branch without touching |

## Energy fix of the tapping kernel (17 Dec, after the review fixes and after the first scoring)

Cause (step-by-step energy accounting): the force slope has a kink at the contact distance g = a0, and the fixed-step RK4 crossed it twice per period (99 % of the energy error per cycle came from those two steps); the trapezoid quadrature of the work doubled the reported error. Fix in `afm_twin/c/tapping_kernel.c`: each time step is split at g = a0 (a few Newton-bisection iterations) and the work is taken from the RK4 stages. Run time rises by 8 to 11 % at the same 256 steps (raising the default to 1024 costs about four times as much). Pass limits unchanged. Tests: `tests/test_energy_conservation.py` (4 tests, all fail on the old kernel). All 25 items rerun: **before 19 pass / 6 fail, after 20 pass / 5 fail; only T3 changed** (T4, C6, A3, A5, A6 still missed; the wrong phase prediction, the force plateau and the adhesion trend are not numerical). Stored: `results/before_energy_fix/`, `results/before_after_energy_fix.json`. The two failed diagnosis verdicts were made with earlier code and stay as they are.

**Independent check** (`independent_check/`, limits written first in `PREDECLARED.md`): scipy `solve_ivp` (DOP853, rtol 1e-12, event at g = a0) against the fixed kernel at 256 steps. 3 of 4 cases are within the limits written beforehand (two T3 conservative cases, one viscous case). The stiff SiO2 case (E* 49 GPa, k 40 N/m, Q 400) **missed our own energy limit of 1e-4 nN nm** (3.6e-4 nN nm per cycle; below the 1e-3 of the check list; amplitude, phase and peak force agree there); at 512 steps it is 9.0e-5 and at 1024 steps 1.7e-5. The limit was not moved.

## After the independent review (17 Dec)

An independent reviewer reproduced the results hash and found real bugs, all reproduced here (`tests/test_review_fixes.py`, one test per fix, each fails on the code before):
1. tapping `kp_ratio` was divided by 10^6 (Kp was 1e-6 too small); 2. the energy-balance phase prediction used the free amplitude at the drive frequency instead of at resonance (wrong only off resonance); 3. the peak force was clamped at 0 nN (wrong for purely attractive scans); 4. the delay buffer delayed one step too long (both C kernels, the Python fallback and the page); 5. `ny > nx` made lines overlap in time, now a ValueError (documented in the API table); 6. `Instrument.noise` and `z_noise` were ignored in tapping, now applied, and the tapping detector noise now does not depend on the time step; 7. tapping did not engage at high setpoint and low gain, now the approach time grows as 1/gain and a failure raises RuntimeError.

These fixes were made after the 25 checks had been scored. All 25 were rerun with **the same limits**: **before 19 pass / 6 fail, after 19 pass / 6 fail, no item changed status** (T3, T4, C6, A3, A5, A6 fail in both). Stored run before the fixes: `results/before_review_fixes/`; comparison: `results/before_after.json`. Values that moved: stability-limit agreement 1.45 % to 1.72 %, tapping-image time-step change 0.019 % to 0.026 %; the other checks changed by less than 1e-8 relative. The two failed diagnosis verdicts were made with the code before these fixes and were not rerun; they stay as they were.

**Where the reviewer was right and wrong:** all seven points reproduced with the reviewer's numbers (Kp 2.2e-7 nm instead of 2.9 nm, phase prediction 1.020, peak force 0 against -0.0005 nN, delay +0.36 % on the stability limit, 2.63 noise ratio, engagement at A/A0 0.984). Two details were off. (a) The reviewer's expected 2.86 nm change "for kp_ratio = 5e-4" is not what the fixed code gives: the 2.86 nm in their run came from kp_ratio = 500 on the old code, which is Kp = 1; with the unit fixed, kp_ratio = 5e-4 is also Kp = 1, and that loop does not engage (it raises RuntimeError), so the regression test uses kp_ratio = 2e-5 (Kp = 0.04). (b) A delay of 0 still acts one step after the measurement (sample and hold), which is unavoidable in a time-stepped loop; the regression test pins exactly that (stable for Ki h g below 2, the old code below 1). The reviewer's `step = 0.05 nm` claim for the literature check is confirmed (below; the twin stays attractive down to zc = 1.5 nm, the reviewer saw 1.25 nm with their step list). Smaller notes taken: a tautology in the post-hoc branch check removed (`or rep`; the strict check still gives 106/106), the notebook's tapping image axis (125 nm, now 500 nm). Two minor items stay as documented limits: the Hertz table stops at 60 nN, and the tip's sphere-to-cone seam sits at 0.94 R instead of R sin 70 deg (a 0.08 % step).

### Three more cause-and-effect results, derived and tested by an independent reviewer

Tested here in `tests/test_review_fixes.py::TestReviewerDerivations` (1 % tolerance; the reviewer's own errors were 0.23 %, 0.42 %, R^2 0.98):
1. **Topography lag depends on stiffness although the deflection error does not:** on a ramp, z_retrace - z_trace = 2 s v / (g Ki) with g = kc / (k + kc); E* 0.005 to 5 GPa changes it from 0.77 to 0.25 nm.
2. **Lateral drift changes the apparent period of a grating:** trace period L0 / (1 + vx/v), retrace L0 / (1 - vx/v).
3. **Viscous contact in closed-loop tapping:** sin(phase) - A/A0 rises linearly with eta, the feedback retracts the cantilever (apparent height rises) and the peak force falls.

## Comparison with published work (read for this package)

- **Garcia and San Paulo, Phys. Rev. B 60, 4961 (1999)** (open PDF at wp.icmm.csic.es/forcetool; read sections I-V): same point-mass DMT model; R 20 nm, Q 400, f0 350 kHz, k 40 N/m, SiO2. They report steplike amplitude transitions for A0 = 10 and 30 nm and a continuous one for 60 nm, with the transition at zc/A0 = 0.67 (10 nm) and 0.97 (60 nm), and intermittent contact inside the attractive regime. **Both comparisons planned before the run failed**: in the first run (0.25 nm steps at A0 = 10 nm) the position of the transition was outside 0.1 of the published value and no intermittent contact inside the attractive regime was found (`results/before_review_fixes/compare_literature.json`). The number "0.975 against 0.97" I quoted earlier was **not** one of the planned measures: it is the point where the amplitude first falls below 0.98 A0, a cut chosen afterwards; contact starts near zc = A0 for any model, so it says little. **Rerun with 0.05 nm steps** (`results/compare_literature.json`; E* 49 GPa, H 6.4e-20 J, a0 0.165 nm, my assumptions): no steplike transition at any amplitude (largest single-step rise 0.01 % of A0 at 10 nm, 0.41 % at 30 nm, 0.14 % at 60 nm); at A0 = 10 nm the twin stays on the attractive branch (phase above 90 deg) down to zc/A0 = 0.16, so there is no transition at all where the paper has one at 0.67; intermittent contact inside the attractive regime appears (2 points at 30 nm, 1 at 60 nm); the planned "transition within 0.1" holds only at 60 nm (1.00 against 0.97), where the curve is smooth and the measure picks the largest numerical wiggle. The earlier jump at zc/A0 = 0.95 for A0 = 10 nm was an artefact of the coarse step (the reviewer's point, confirmed). **Net: the twin does not reproduce the published small-amplitude behaviour.** A run with a0 = 0.3 nm is kept (`results/compare_literature_a0_0.3.json`). Cause not found: the published adhesion, a0 and modulus are not all stated in the text I read. **Round 4, after the fact, after the energy fix: still fails.** No bug found. The contact distance a0, which the paper does not print, decides the 10 nm case (a0 = 0.165 nm, our value: no transition; 0.190 nm: a transition at 0.67 as published), and the start condition matters as well; this was found after the fact and is **not** agreement. The step height and the 30 and 60 nm cases still disagree.
- **Sahin, arXiv:0712.2833** (read): measured force waveforms agree with the steady-state equations for a 70 kHz cantilever, and an attractive regime can contain intermittent contact while the net interaction stays attractive. This matches the six touching-but-attractive points of the failed branch check.
- **Villarrubia, J. Res. Natl. Inst. Stand. Technol. 102, 425 (1997)** (PMC4882144, read abstract and sections 1-3): the image is the dilation of the surface by the tip, which is what `dilate` computes.
- **Orun et al., arXiv:1204.3013** (read) reports Albrecht et al., J. Appl. Phys. 69, 668 (1991): cantilever time constant 2Q/omega_n. I did not open Albrecht itself. Cleveland et al., Appl. Phys. Lett. 72, 2613 (1998), the phase-dissipation relation, I know only as cited by Sahin; the check here uses the power balance of a driven damped oscillator, derived in `scripts/checks_tapping.py`.

## Diagnosis failed twice

Could a model name the hidden cause (gain too low or high, too fast, drift, blunt tip, nothing wrong) from the images? Both tests were written before scoring and **failed** (`diagnosis/`):

- From one scan, 240 unseen cases: 68.8 % correct (80 % needed), "nothing wrong" left alone in 30 % (90 % needed). Smooth surfaces were read as a blunt tip.
- With one extra scan at other settings and two new surface types, 180 unseen cases: 76.1 % acceptable (85 % needed), "nothing wrong" not blamed in 43 % (90 %), and the probe scan broke its force limit in 6.1 % (5 % allowed). The extra scan did add 12.8 points over one scan.
These verdicts were made with the code before the review fixes and were not rerun. The diagnosis is not part of this package's claims.

## Limits

One twin, no real scan, no calibration to an instrument. Point-mass first mode only. Instrument constants (piezo, delay, noise) are assumed round numbers. Contact adhesion has no hysteresis. Surfaces are synthetic. `ny <= nx` (see API). With no compiler, tapping does not run and contact mode is slow and slightly less accurate.

## Layout

`afm_twin/` package and C kernels; `reproduce.py`; `scripts/` checks, trends, comparison, figures, notebook builder; `tests/`; `page/` page sources and the built page; `notebooks/`; `results/` outputs of `reproduce.py`; `diagnosis/` the two failed diagnosis tests (code, plans, hashes, stored verdicts; the large case tables are not stored); `requirements.txt`.

Credits: numpy, scipy, matplotlib; the papers above. AI tools: Claude (coding assistant).
