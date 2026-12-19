# Whole-map benchmark and reproduction guide

[Project overview](../README.md) · [Regional sampling](decision.md) · [Interpolation and tip models](robustness.md) · [Open the benchmark](https://uegn.github.io/chemical-interaction-mapping-afm/?view=study)

This is the original four-policy experiment and its separate fixed-budget replication. **Adaptive** here reallocates readings between heights and can stop early. The later **active** design changes XY sites for a regional comparison at a fixed budget. They answer different questions.

## What’s in the dataset?

The [CoPc/Au(111) dataset](https://doi.org/10.5281/zenodo.25105350) contains **two stacks of images of the same molecule on gold**, not a single AFM topograph. At a fixed tip height, each pixel records a signal rather than the height of the surface. Pick one pixel and move through the stack: you get a curve showing how that signal changes as the probe moves away.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/dataset_dark.png">
  <img src="../results/dataset.png" alt="Two images of cobalt phthalocyanine on gold at the closest recorded height. Rings at the same pixel link the frequency-shift and tunneling-current images to two curves versus height.">
</picture>

- **Left · Frequency-modulation atomic force microscopy (FM-AFM).** Color shows the shift in the probe’s resonance frequency, Δf, in hertz. We use this channel to estimate interaction energy.
- **Middle · Scanning tunneling microscopy (STM).** Color shows the electrical current between the tip and sample. The file stores nanoamps; the plot uses picoamps on a fixed linear scale. This channel gives context but is not used for the energy reconstruction.
- **Right · One location, many heights.** At the white rings (x = y = 10 Å), raising the tip by 1 Å reduces the current from about 91 to 17 pA. The frequency shift follows a different path: it starts at −1.98 Hz, reaches −6.19 Hz at 0.89 Å, then turns back toward zero. The curves show the first 5 Å of the full 30 Å range.

The sample is cobalt phthalocyanine (CoPc) on the (111) face of gold. Each channel is a **200 × 200 × 3,001** array ordered as [y, x, z]. The lateral coordinates span 0–19.9 Å in 0.1 Å steps, roughly 2 nm across. Heights run from 0 to 30 Å in 0.01 Å steps; zero denotes the closest plane, not contact. The file also contains instrument settings and noise estimates at 38 heights for each channel.

These are **processed, interpolated experimental data**, not 3,001 independent raw scans. The [video introduction](../submission/overview.mp4) steps through the stored planes from 0 to 3 Å with fixed color scales. A dark pixel does not establish a physical cutoff. During the simulated experiment, the algorithm receives individual readings from TipVoxel, never these complete images.

## Why a pair of images is not enough

Neither image measures energy directly. To estimate the energy at one point, we need frequency shifts over a range of heights. Recording a full height curve at every position takes time. Moving too quickly also has a cost: the frequency tracker can still be responding to the previous position when we take the next reading.

The whole tip contributes to the signal. We expect the wider body of the tip to produce a broad background, while the last few atoms at its **apex** are sensitive to the site directly underneath. A map can reproduce the background yet miss the differences between neighboring sites. Those differences are the **chemical contrast** we want to preserve.

## What the scan must do

For [Microscopy Hackathon 3, challenge 3.5](<https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/3.%20Active%20Experiment/3.5_Chemical%20Interaction%20Mapping%20of%20Surfaces%20with%20Atomic%20Force%20Microscopy/3.5_README.md>), we simulate the scan and ask **where to measure, at which heights, and how long to wait**. The aim is to use as few readings and as little time as possible while recovering the 3D energy map U(x, y, z), estimating the apex and bulk contributions, and quantifying uncertainty.

We test two different claims. On CoPc, we compare a sparse scan with an energy map reconstructed from all recorded frequency shifts. That tests sampling accuracy. On a synthetic surface, we know the energy and both tip contributions independently, so we can also test whether the reconstruction separates them correctly.

**Result for this sample:** The fixed physics-based scan took **15 simulated seconds and 300 readings**. It met both error targets on 6/6 primary noisy runs and 24/24 fresh noise runs. A settled raster and uniform subsampling never met both within 45 s. Adaptive allocation also passed at 15 s, but its automatic stop at 25 s failed on all six primary runs. We found no speed advantage from adaptation here.

## What counts as success?

The [frozen protocol](../protocol.json) uses a 64 × 64 grid, x and y from 0.5 to 19.4 Å in 0.3 Å steps. This leaves a margin for drift. Heights are relative to the closest recorded plane, **not** absolute tip–sample distances. Every pixel and every included height has equal weight. A run must pass all three tests at the same checkpoint:

1. Total potential RMSE ≤ **50 meV**, pooled over z = 0, 1, 2, 4 and 8 Å.
2. Lateral-contrast RMSE ≤ **12.5 meV**, pooled over z = 0, 1 and 2 Å. Subtract each map's own mean at each height before differencing.
3. Beat a laterally flat map on contrast: its error is 23.00 meV on CoPc and 8.71 meV on the synthetic sample.

These are engineering tolerances, not an official rubric or experimental resolution. They correspond roughly to twice and half a room-temperature thermal energy, allowing more absolute background error than contrast error. Success is **pooled**, not required at every height: even the recommended scan has 13.97 meV mean contrast RMSE at z = 0 in the replication.

## Matched comparisons

**Primary CoPc experiment, independent noise per reading.** Cells show mean ± sample SD across six paired seeds, in meV. “First hit” is the median first measured crossing among successful runs, determined **offline**. The budget cap is 45 s. The fixed design is the control for adaptation.

| Method                  | Reads at 15 s |      Total RMSE at 15 s |     Contrast RMSE at 15 s | First hit / reads    |   Ever passed |
| :---------------------- | ------------: | ----------------------: | ------------------------: | :------------------- | ------------: |
| Settled raster          |           100 |          87.05 ± 23.30 |            91.50 ± 23.82 | Not reached          |           0/6 |
| Uniform interpolation   |           300 |           56.79 ± 8.09 |             62.02 ± 8.10 | Not reached          |           0/6 |
| **Fixed physics** | **300** | **13.64 ± 3.26** | **12.433 ± 0.029** | **15 s / 300** | **6/6** |
| Adaptive physics        |           300 |           13.64 ± 3.26 |           12.436 ± 0.033 | 15 s / 300           |           6/6 |

At **equal count** (300), the raster took 45 s and scored 72.62 / 77.09 meV (total / contrast); the other three rows above already use 300. At **equal time** (45 s), uniform scored 53.99 / 58.62, fixed 15.15 / 12.22 and adaptive 15.18 / 12.29 meV, each with 900 readings. Neither physics method passed at 10 s. We did not interpolate crossing times or assign a speedup ratio to a method that never passed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/cost_dark.png">
  <img src="../results/cost.png" alt="Run means and SD against seconds and reading count, with separate total and contrast limits">
</picture>

The [primary results](../results/metrics.json) and [individual trials](../results/trials.json) cover 88 full trajectories (66,000 measured endpoints): two surfaces × four policies × (one clean, six noisy, two drift and two bandwidth runs). Each method uses a new, unmodified TipVoxel session per run. Common comparisons are at 15/30/45 s and separately at 100/200/300 readings. Fast policies also report every 5 s. Benchmark trajectories continue after the first online stop **only** for offline scoring; the scanner never uses future observations.

Development used noise seeds 17 and 29 on these same surfaces. The protocol was frozen in `9053b57` and the two physics designs in `ae92efd` before scoring the primary seeds 101, 211, 307, 401, 503 and 601. The holdout is **noise**, not a new molecule. Methods share standard-normal streams by reading index within a seed, not identical coordinates.

### A fresh test at a fixed budget

After seeing the primary result we [specified a replication](../replication.json) at 15 s in `7849d06`, then ran both designs on 24 new paired noise streams (1001–1024; 14,400 further readings). No retuning. Do not pool these with the original six or interpret them as 24 different specimens.

| CoPc, 15 s | Total RMSE (meV) | Contrast RMSE (meV) | Joint passes | Exact 95% CI for pass probability |
| :--------- | ---------------: | ------------------: | -----------: | --------------------------------: |
| Fixed      |    18.57 ± 7.21 |     12.404 ± 0.024 |        24/24 |                        85.8–100% |
| Adaptive   |    18.59 ± 7.18 |     12.433 ± 0.024 |        24/24 |                        85.8–100% |

Adaptive minus fixed contrast RMSE was **+0.029 ± 0.028 meV** across pairs. That small difference and the narrow margin to the target argue against claiming superiority for adaptive design. The intervals above are two-sided Clopper–Pearson intervals for repeated noise draws under this model, **not** pixel uncertainty. [Replication scores and per-seed results](../results/replication.json).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/fixed_dark.png">
  <img src="../results/fixed.png" alt="Dense inversion, estimated total potential, apex residual, corner bulk and nominal uncertainty at three heights for the fixed design">
</picture>

## How the scan works

### Instrument and cost

[TipVoxel v1.1.0](https://github.com/yunusedogan/TipVoxel/tree/7e7827567af4ac62e67e88ad788c1be5f5c39daa) simulates instantaneous XY motion, first-order Z settling (15 ms) and a phase-locked loop (PLL). The drive shift is **not** the equilibrium frequency shift. The file supplies k = 2080 N/m, f₀ = 28,520 Hz and amplitude A = 40 pm = 0.4 Å; bias is 1 mV. The simulator defaults Q = 3000, proportional gain 8 Hz/rad and integral gain 300 Hz/(rad·s) are assumed known, not fitted to the test trajectories.

- The [measurement layer](../src/afm/measure.py) resets exactly once at (10, 10, 0) Å, discards the free reading, and exposes only commanded positions, metering and noisy end-of-dwell current, drive and phase. No amplitude, true position, clean signal, state diagnostics or free calibration trace reaches a policy. Current is recorded but not used: it is not a direct energy observation, and no benefit from current scouting is claimed.
- All methods count every move and hold, checked against simulator time and count. No extra per-run scout, calibration or drift check is omitted. Minimum dwell is 10 ms for both operations, an assumed 100 Hz ceiling, not a hardware specification. There is no extra travel, reset, flyback or computation charge in simulated time.
- For current and drive the wrapper interpolates the file's 38-point standard-deviation profiles by PCHIP at **commanded z**, clamping to endpoint values. Primary noise is one independent Gaussian draw per channel per reading (m = 1); repeats cost readings. Phase noise is an assumed 2 mrad SD, corresponding to 0.016 Hz through the proportional gain, small but not negligible versus 0.035–0.048 Hz drive noise. No amplitude observation or coordinate-seeded noise. The clean case sets m = 0. Other detector correlations are unknown.
- [Offline step tests](../results/instrument.json) sampled every 10 ms through 250 ms. XY, upward and downward steps first **stayed** within 0.035 Hz of the final equilibrium diagnostic at 110, 120 and 130 ms. Overshoot makes a first entry into the band unreliable. These are three examples, not a worst-case bound. This one-time characterization used 75 readings / 0.75 s, plus 72 timing calls / 4.56 s. It is separate from every scan.
- Wall time matters for reproduction, not scoring. Retaining HDF5 dataset handles for chunk caching, without indexing either signal, reduced representative 30 ms fixed-height calls from 134 to 26 ms wall time and 150 ms calls with Z changes from 801 to 96 ms (six calls per setting). Timing varies by machine. Only offline evaluation accesses dense signal arrays.

### Four acquisition policies

[Baselines](../src/afm/baseline.py) use progressive interlaced 5 × 2 serpentine rasters per height, direct drive observations, piecewise linear XY interpolation (nearest outside the convex hull), PCHIP along z on a 0.05 Å grid and the same energy inversion. **Settled raster** uses 150 ms everywhere and ten near-weighted heights (0, 0.8, 1.8, 3.2, 5, 7.5, 11, 16, 22, 30 Å). **Uniform** uses ten equally spaced heights, 140 ms at the first point per plane and 40 ms thereafter. These comparisons change several features together; they do not isolate the value of transient correction.

[Fixed and adaptive scans](../src/afm/policy.py) both collect 100 readings per 5 s packet. The first site of each of the 15 planes gets 135 ms; the other 85 sites in the packet get 35 ms each. The fixed counts below are also the first adaptive packet.

| z (Å)   |  0 | 0.5 |  1 | 1.6 | 2.3 | 3.2 | 4.5 | 6 | 8 | 10 | 13 | 16 | 20 | 25 | 30 |
| :------- | -: | --: | -: | --: | --: | --: | --: | -: | -: | -: | -: | -: | -: | -: | -: |
| Readings | 11 |   9 | 11 |   9 |   8 |   7 |   6 | 5 | 4 |  4 |  4 |  4 |  5 |  6 |  7 |

Within each plane, greedily minimize integrated posterior variance on a 19 × 19 candidate lattice without repeating sites. The spatial prior is Matérn 3/2 with length min(5, 2.2 + 0.45z) Å and design nugget 0.005. This ordering is independent of signal values. Only **adaptive** reallocates the next packet's 55 near sites among the first six heights. Keep at least half the fixed allocation per level, rounded up, then maximize measured spatial variance × mean squared energy sensitivity / [n(n+1)] for each remaining site. This approximates marginal error reduction for variance proportional to 1/n at constant cost. The other 45 readings constrain the background.

[Transient correction and spatial reconstruction](../src/afm/reconstruct.py) use the first drive shift per level as settled. For each short XY dwell, propagate the preceding noisy phase and drive with a linearized PLL matrix exponential, then estimate a constant equilibrium shift from both new channels by generalized least squares. The weights include previous and current measurement noise, with nominal drive SD 0.04 Hz. This assumes near-lock motion and negligible residual Z change. See [Wagner’s cantilever dynamics](https://arxiv.org/abs/1810.04237).

Near planes use ordinary kriging with unknown constant mean and noise-subtracted sample power. Very low-power planes and all levels above 3.2 Å are pooled laterally. At the higher knots, continue only the 2.3 Å plane's centered contrast with multiplier exp[−(z−2.3)/1.3]. This development choice is a regularizer, not an identified force law. Natural cubic interpolation to a 0.02 Å mesh precedes inversion. The method estimates the background from **paid readings**, not the dense lateral mean.

### Energy, tail and component convention

[Inversion](../src/afm/physics.py) implements [Sader &amp; Jarvis (2004), Eqs. 9–10](https://doi.org/10.1063/1.1667267). For separations s, z and A in Å, drive corrected to equilibrium in Hz and elementary charge e in coulombs, the approximate potential in eV is

$$
U(z)=\frac{2k\,10^{-20}}{f_0 e}\int_0^{30-z}
\Delta f(z+s)\left[s+\frac{\sqrt{As/\pi}}4+\frac{A^{3/2}}{\sqrt{2s}}\right]\,ds .
$$

Integrate each piecewise linear segment analytically, including the integrable endpoint singularity and partial first panel. The force option gives nN and accounts for the cutoff jump. We set Δf to zero beyond 30 Å and U(∞) = 0. The processed upper planes are not a measured asymptote. Continuing the final plane's mean observed drive with a common 5 Å exponential instead shifts mean adaptive 15 s U by **−22.58 meV at 0 Å** and **−17.46 meV at 8 Å**. It leaves lateral contrast unchanged; it is a sensitivity test, not a correction.

Bulk is the average reconstructed energy in the four corners where both |x−9.95| and |y−9.95| ≥ 7.5 Å, broadcast across each plane. These corners are a **proxy** for bare substrate away from the centered molecule. Apex is total minus bulk. This convention assigns any site-independent apex signal to bulk and any lateral bulk structure to apex. Using the full-plane mean instead changes each component by **19.27 meV RMS** on average at 15 s (adaptive CoPc), with no change in total. Neither split is uniquely identified.

## What failed, and why it matters

The adaptive scanner stops after two consecutive packets whose predicted RMS errors satisfy both tolerances and whose predicted contrast error is below the estimated contrast signal, or at the cap. The calculation uses only the current candidate-grid reconstruction. In the six primary noisy CoPc runs, it stopped at **25 s / 500 readings**: mean total 16.48 meV, contrast **12.624 meV**, **0/6 passed**. Fixed at that cost scored 12.197 meV contrast. The adaptive trajectories passed again at 30 s. Accuracy need not improve monotonically, and the online rule is not a certificate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/sampling_dark.png">
  <img src="../results/sampling.png" alt="Adaptive sampling sequence at two heights and allocation compared with fixed at the same budget">
</picture>

At 25 s in seed 101, adaptation increased the 2.3 Å allocation from 40 to 85 and cut z = 0 from 55 to 35. Across seeds the largest deterioration was at z = 0 (13.64 → 14.70 meV contrast RMSE). This is consistent with overvaluing the plane used for continuation. It does not establish that reallocation alone explains the failure. A development variant prioritizing strong lateral gradients also concentrated sites without a clear improvement.

**A small frequency shift can matter after integration.** In an offline control, replacing every dense frequency-shift knot at z ≥ 5 Å by its lateral mean changes near-energy contrast by **12.20 meV RMS**. Thus “below single-read noise” does not mean negligible in U. We cannot tell how much of that structure is physical versus processing. Independent high-plane fits were vulnerable to noise in development. A worthwhile next test is a separately validated, spatially correlated far-field error model before trying another stopping rule.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/contrast_dark.png">
  <img src="../results/contrast.png" alt="Dense and estimated contrast, and signed errors, at zero and four angstroms">
</picture>

Replaying the **same adaptive observations** at 15 s without transient correction raised total / contrast RMSE from 13.64 / 12.44 to 14.60 / 12.53 meV. Removing only the contrast continuation gave 14.21 / 13.40. These are reconstruction ablations, not new feedback runs. Raw drive actually gave slightly lower total error at 45 s (15.07 vs 15.18 meV). There is no universal correction gain.

<details>
<summary>Adaptive stop: total, apex, bulk and uncertainty maps</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/maps_dark.png">
  <img src="../results/maps.png" alt="Adaptive online stop at 25 s; not the recommended design">
</picture>

</details>

### Noise and drift sensitivity

CoPc at 15 s, mean **total / near contrast RMSE** in meV. The two stress tests are separate, exploratory runs (seeds 101 and 211). The clean run uses no added measurement noise; dynamics remain active.

| Condition          | Settled raster |         Uniform | Fixed physics | Adaptive physics |
| :----------------- | -------------: | --------------: | ------------: | ---------------: |
| Clean, m = 0       |  17.06 / 20.45 |   20.15 / 22.48 | 10.84 / 12.38 |    10.87 / 12.41 |
| Dwell-scaled noise |  77.25 / 76.54 | 104.33 / 109.58 | 26.70 / 12.61 |    26.72 / 12.50 |
| Unobserved drift   |  76.13 / 76.69 |   56.23 / 59.76 | 16.22 / 12.45 |    16.23 / 12.42 |

- Multiplying all noise SDs by √(0.15 s / dwell) is a bandwidth sensitivity test, **not a measured law**. At 15 s, fixed passed 0/2 and adaptive 1/2 (unrounded mean contrast 12.504). Median first hits became 20 s / 400 and 25 s / 500 respectively. Both passed 2/2 at 45 s; neither simple baseline did. The precise 15 s claim depends on the noise assumption.
- Hidden drift (+0.008, −0.006, 0) Å/s moves the probe 0.45 Å in 45 s. We score against the original frame without drift correction. Both physics designs passed 2/2 at 15 s. This does not cover other directions, larger displacements or vertical drift.

### What if the instrument parameters are wrong?

A separate [one-at-a-time stress test](../run_mismatch.py) changed an internal TipVoxel parameter **without passing that change to the estimator**. Each row uses the same six new noise seeds (4101–4106), fixed design, 15 s and 300 readings. The test was specified in `bb77c45` before these runs. Values are means, not an uncertainty budget for a real instrument.

| Actual simulator setting | Total RMSE (meV) | Contrast RMSE (meV) | Map passes |
|---|---:|---:|---:|
| Nominal | 19.89 | 12.421 | 6/6 |
| Z time constant 30 instead of 15 ms | 19.78 | 12.417 | 6/6 |
| Q = 4500 instead of 3000 | 19.95 | 12.407 | 6/6 |
| PLL integral gain 210 instead of 300 Hz/(rad·s) | 19.80 | 12.422 | 6/6 |

None of these individual changes broke the map test in this small sample. The bandwidth test above did. We did not test combinations, detector correlations or abrupt tip changes. [All trial scores and coverage](../results/mismatch.json).

### Independent synthetic check

The [forward model](../src/afm/reference.py) writes a 101 × 101 × 1201 TipVoxel volume with the same instrument and noise profiles. Known U is a sum of components Uₗ = uₗ(x,y) exp(−z/ℓ): uniform bulk −0.65 eV with ℓ = 3.6 Å, attractive Gaussian lobes and core with ℓ = 1.25 Å, and repulsion with ℓ = 0.47 Å. For closest approach z, each component contributes

$$
\Delta f_\ell=\frac{f_0 e\,10^{20}}{k A \ell}\exp(-A/\ell) I_1(A/\ell)\,U_\ell .
$$

This is the finite-amplitude angular integral for an exponential under the frequency-perturbation model, checked independently by quadrature. It is **not** the inverse operator run backwards. Data are float32; truth is the continuous analytic energy. Even inverting the dense, noise-free analytic curves gives **11.73 meV** total RMSE versus truth: inversion and cutoff bias can remain with perfect sampling. This is a control, not a lower bound on every noisy fit.

| Synthetic, noisy, 15 s, six runs | Total | Contrast |  Apex |  Bulk |
| :------------------------------- | ----: | -------: | ----: | ----: |
| Settled raster                   | 86.51 |    89.70 | 89.61 | 53.77 |
| Uniform                          | 54.34 |    57.92 | 56.33 | 11.37 |
| Fixed physics                    | 13.71 |     3.94 |  3.53 | 11.88 |
| Adaptive physics                 | 13.56 |     3.28 |  2.71 | 12.48 |

All entries are mean RMSE in meV. Both physics methods first passed at a median 5 s / 100 readings (5/6 at 5 s, 6/6 at 15 s); neither other method passed by 45 s. Adaptation helped this synthetic apex but not the 15 s bulk. The plane-mean split instead gave 6.21 / 9.42 meV adaptive apex / bulk RMSE. This synthetic example favors a spatially uniform background and does not identify the real tip geometry.

### What the uncertainty maps mean

Nominal **pointwise** 95% intervals are total U ± 1.96 working SD. Propagate near-plane kriging variances through the energy weights, averaging independent and fully coherent error models. Add a heuristic residual SD of 1.5% of the pooled far contribution and propagate pooled mean variances separately. These are development assumptions, not a posterior for model bias, tail choice, calibration, drift, inversion or the individual components. No simultaneous coverage claim.

Each cell below is **mean coverage (%) / mean full width (meV)**. Compute fractions within each run, then average over seeds. Pixels are correlated, not independent trials. The linked JSON files include between-run SDs at fixed checkpoints and the underlying trial scores.

| Surface and checkpoint              |         0 Å |        1 Å |        2 Å |        4 Å |        8 Å |
| :---------------------------------- | -----------: | ----------: | ----------: | ----------: | ----------: |
| CoPc fixed, 15 s, 24 new seeds      | 97.3 / 102.1 | 95.2 / 85.1 | 94.1 / 75.6 | 93.9 / 64.4 | 94.6 / 48.0 |
| CoPc adaptive, 15 s, 24 new seeds   |  96.7 / 99.4 | 94.9 / 83.5 | 93.9 / 75.1 | 93.9 / 64.4 | 94.6 / 48.0 |
| CoPc adaptive stop, 6 primary seeds |  94.1 / 81.1 | 92.3 / 68.0 | 90.9 / 60.9 | 89.6 / 51.5 | 85.1 / 37.6 |
| Synthetic fixed, 15 s, 6 seeds      |  98.3 / 85.6 | 99.3 / 75.9 |  100 / 70.5 |  100 / 61.7 |  100 / 47.1 |
| Synthetic adaptive stop, 6 seeds    |  83.1 / 59.8 | 83.3 / 52.8 | 83.3 / 48.7 | 83.3 / 41.9 | 83.3 / 31.4 |

The synthetic adaptive stop passed 6/6 at 30–35 s, yet coverage was low. On CoPc, the 24-run fixed coverage SD at 8 Å was 15.7 percentage points. A run-wide background error can move most pixels together. **Passing an RMSE target is not the same as calibrated uncertainty.**

## Reproduce

Tested on Windows 11, CPU, Python 3.14.6. Plotly’s Kaleido image export requires a local Chrome or Chromium installation; if needed install Chrome with the virtual environment’s `plotly_get_chrome` command. The HTML, PDF, MP4 and plots already in this repository require no rebuild. Commands below are PowerShell from the repository root. The virtual environment, third-party checkout, HDF5 files and scratch logs are not distributed. Use an empty sibling data directory or point `AFM_DATA` at an existing one containing the two inputs.

```powershell
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:AFM_DATA = Join-Path (Split-Path -Parent (Get-Location).Path) "chemical-interaction-mapping-afm-data"
$tv = Join-Path $env:AFM_DATA "TipVoxel"
# Only if the checkout is missing:
git clone https://github.com/yunusedogan/TipVoxel.git $tv
git -C $tv checkout --detach 7e7827567af4ac62e67e88ad788c1be5f5c39daa
```

Obtain **CoPc_Current_FrequencyShift_clean.h5** from [Zenodo 25105350](https://doi.org/10.5281/zenodo.25105350) if missing and place it next to the TipVoxel folder, not inside it. Expected size: 286,240,479 bytes. SHA-256: `441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398`. The runners reject a mismatch, incorrect simulator commit or changed tracked simulator files. Do not overwrite a mismatched file.

```powershell
Get-FileHash (Join-Path $env:AFM_DATA "CoPc_Current_FrequencyShift_clean.h5") -Algorithm SHA256
& $py -m pytest --rootdir="$tv" -q "$tv\test_tipvoxel_api.py" "$tv\test_probe_dynamics.py" -p no:cacheprovider
& $py -m pytest -q

# Standalone acquisition, without evaluation or a dense reference:
& $py scan.py
& $py scan.py --method adaptive --seconds 45 --heights 0 1 2 4 8

# Full primary benchmark, replication and supplementary studies:
& $py run.py all --workers 6
& $py run_decision.py --workers 5
& $py run_evidence.py  # offline, after decision logs exist
& $py run_reuse.py --workers 5  # repeat-scan control, also needs decision logs
& $py run_balance.py --workers 5
& $py run_mismatch.py --workers 3
& $py run_robustness.py --workers 3

# Figures, two-page PDF, silent two-minute cut and completely offline HTML:
& $py present.py --voice-ready
& $py build_explorer.py --refresh-observations

# Optional: reproduce the original narrated film on Windows with Microsoft Zira installed.
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\submission\voice.ps1
& $py present.py --reuse --video
```

[Standalone scanner](../scan.py): default fixed/noisy, seed 101, 15 s. The output pair in `runs/` is a JSON command log and a compressed NumPy archive with axes `x_A`, `y_A`, `z_A` and arrays `total_eV`, `apex_eV`, `bulk_eV`, `sd_eV` in **[z,y,x]** order. The SD is for total energy. Default z = 0 to 29.9 Å at 0.1 Å; the benchmark only validates the declared heights. Filenames use the budget cap, not the actual stop; inspect the last reading for cost.

[Benchmark runner](../run.py): `prepare` verifies inputs, times steps and builds synthetic and dense references; `acquire` records all primary trajectories; `analyse` scores saved prefixes and redraws the figures; `replicate` runs the separate paired study. `all` runs these in order. Use `--resume` only for unchanged code, inputs and protocol. For development only, use `acquire --dev --methods fixed adaptive` then `analyse --dev` after preparation. Each worker owns its simulator; BLAS runs single-threaded. Budget several hundred MB of scratch space. Machine timings and media metadata can differ between builds.

The [regional controls](decision.md) use 48 comparison sessions, 60 allocation-sweep sessions and 36 repeat-scan controls (10,800 additional readings). The [reconstruction checks](robustness.md) reuse primary logs plus seven new structured-synthetic scans. [The offline evidence audit](../run_evidence.py) replays the feedback choices, builds three site spectra and rescores masks on both grids without additional readings. [Presentation code](../present.py) uses the saved primary and decision logs to regenerate the animations and supplementary figures; `--reuse` skips Plotly rendering and requires the corresponding images and scratch frames. The [silent recording cut](../submission/voice-ready.mp4) follows the nine cues in the [recording copy](../submission/recording-copy.txt); it does not replace the narrated film. [The explorer exporter](../build_explorer.py) without flags uses the included [metered observations](../viewer/fixed_scan.csv.gz), published results and original CoPc file. It does not need a fresh acquisition. Install [notebook extras](../requirements-notebook.txt) only to run the [Jupyter explorer](../CoPc_Explorer.ipynb).

## Sources, sharing and open questions

- [Dogan, Zahl, Altman &amp; Schwarz, CoPc/Au(111) data](https://doi.org/10.5281/zenodo.25105350), CC BY-NC 4.0. Maps and measurements here are transformed analyses, not unmodified input. [License](https://creativecommons.org/licenses/by-nc/4.0/).
- [TipVoxel](https://github.com/yunusedogan/TipVoxel), PolyForm Noncommercial 1.0.0. Neither input is bundled. Respect their separate terms.
- [Sader &amp; Jarvis, Applied Physics Letters (2004)](https://doi.org/10.1063/1.1667267) for inversion; [Wagner](https://arxiv.org/abs/1810.04237) for dynamics. Challenge by Eric Altman and Yunus Dogan.

**Questions for the organizers:** Which heights and relative penalties for background, contrast, time and count should define success? Is an operational bare-substrate residual acceptable as “apex,” or is a particular physical decomposition required? What detection bandwidth, phase noise and drift should a competitive acquisition assume?
