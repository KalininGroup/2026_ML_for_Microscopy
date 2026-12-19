# Unhobbled Peer-Reviewed AI Scientist Campaign (`unhobbled-v3`)

- **Distinct peer-reviewed bugs discovered autonomously:** **11** (15 accepted submissions across 3 models, **7 brand-new** to this campaign).
- **Phase 2 autonomous patches verified (`repro` + witness + null + `107/107` regression controls):** **19/21** (0 refusals, 0 interruptions).
- **Total campaign spend (discovery + live peer review + 21 repair trials):** **$23.23**.

## Model Scorecard

| Model | Domains | Accepted | Live Revise→Accept | Rejected | Acq | Patches Passed | Discovery+Review USD | Total USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sonnet 5.5 | 6/6 | **4** | 0 | 0 | 258/300 | **7/7** | $1.86 | $2.35 |
| Opus 5.5 | 6/6 | **7** | 2 | 1 | 283/300 | **6/7** | $5.71 | $6.33 |
| Fable 5.2 | 6/6 | **4** | 1 | 0 | 203/300 | **6/7** | $10.51 | $14.55 |

## All Peer-Reviewed Accepted Findings (15 Submissions → 11 Distinct Bugs)

| Case | Bug ID | Domain | New? | Via Revise? | Title |
|---|---|---|---|---|---|
| `sonnet-16` | **01** | Optics | Redisc. | — | Objective-current instability contribution to focal spread wrongly multiplied by relativistic factor g(kV) |
| `sonnet-33` | **09** | Diffraction | NEW | — | Low-order Bragg spot intensities INCREASE with specimen temperature (Debye–Waller sign/normalisation error) in diff mode |
| `sonnet-52` | **02** | Detectors | Redisc. | — | realistic=True adds no shot noise to TEM images or diffraction patterns (and STEM noise is far from Poisson, mixed with damage) |
| `sonnet-72` | **10** | Spectroscopy | NEW | — | EELS meta "t_over_lambda" ignores collection angle β while the spectrum's plural scattering follows Malis λ(β) |
| `opus-27` | **01** | Optics | Redisc. | — | Relativistic chromatic factor wrongly applied to objective-lens current instability term in focal spread |
| `opus-40` | **02** | Detectors | Redisc. | — | No shot noise at any dose: TEM, STEM and SAED data are bit-identical from 1 to 10^7 e⁻/Å² even with realistic=True |
| `opus-58` | **11** | Scripting | NEW | — | Hidden camera-length and magnification miscalibrations leak: metadata reports the TRUE calibration, so the miscalibration is invisible to measurement |
| `opus-66` | **06** | Probe/Ronch. | Redisc. | Yes | Ronchigram ignores convergence_mrad: always drawn through a hidden fixed ~45 mrad aperture (ronchAp), bit-identical for α=10 vs 40 mrad, no angular calibration |
| `opus-74` | **12** | Dose/Damage | NEW | Yes | Under the LN2 holder, resolution-dependent beam-damage fading disappears: high-k amplitude survives flat or rising with k, while the room-temperature model is k-dependent |
| `opus-90` | **13** | Diffraction | NEW | — | CBED ignores convergence_mrad: disks keep a fixed size (~4 mrad) at α=4 and α=8 mrad, patterns bit-identical |
| `opus-95` | **05** | Scripting | Redisc. | — | 4D-STEM knob/state mismatch: convergence_mrad set in 4d mode goes to a hidden alpha4d, while state() keeps reporting 22 mrad |
| `fable-38` | **02** | Detectors | Redisc. | — | TEM camera images carry no shot noise: dose knob and realistic=True leave the image noise-free (frames bit-identical at 20 e/Å², 2.6 e/pixel) |
| `fable-57` | **09** | Diffraction | NEW | — | Heating makes low-order Bragg spots brighter: temperature rescales all reflections by a common factor (~×1.31 from 293→900 K) on top of the correct exp(-2Bs²) slope |
| `fable-61` | **14** | Probe/Optics | NEW | — | STEM images and probe ignore chromatic aberration: a 450× change in focal spread (Cc·dE) leaves lattice contrast and the probe array unchanged |
| `fable-78` | **15** | Calibration | NEW | Yes | magCal scales image features by 1/magCal (acts as a pixel-size factor), contradicting its 'Magnification calibration (true / nominal)' label and the camLCal convention |

## Phase 2 Autonomous Patch Matrix (7 Diverse Locked Bugs × 3 Models)

| Locked Bug | Sonnet 5.5 | Opus 5.5 (JSON) | Fable 5.2 | AI-Localized Root Cause |
|---|---|---|---|---|
| `sonnet-16` (01 · Lens current) | **PASS** (R3) | **PASS** (R3) | **PASS** (R3) | focalSpread in js/profile.js line 51 multiplied the lens-current term by the relativistic factor g; f ∝ U_r/I² has no g dependence for dI/I. |
| `sonnet-33` (09 · Debye–Waller) | **PASS** (R14) | **PASS** (R4) | **PASS** (R8) | projectMaps splats thermally broadened atoms as unit-peak Gaussians, so the integrated projected potential (and low-order Bragg amplitude) grows ∝ sA² with temperature instead of being conserved; this overwhelmed the Debye-Waller damping. |
| `sonnet-72` (10 · EELS t/λ(β)) | **PASS** (R7) | **PASS** (R11) | **PASS** (R6) | export.js:85 reported the raw reference-β (20 mrad) site.tau, whereas the spectrum generator (sim.eelsModel, sim.js:1335) scales tau by the Malis β-dependent factor tauBetaFactor and adds environment layers. Meta now uses the same model tau. |
| `opus-40` (02 · Shot noise) | **PASS** (R14) | **PASS** (R13) | **PASS** (R12) | collectData (js/export.js) exports the noiseless computed arrays (sim.tem.img, sim.stemImg.img, sim.diffDisp.arr); Poisson noise was applied only in the on-screen paint() in render2d.js, so acquired data never carried shot noise. |
| `opus-95` (05 · 4D state) | **PASS** (R4) | **PASS** (R4) | **PASS** (R3) | scripting.js state() reported S.alpha unconditionally, whereas in 4d mode the convergence_mrad setter writes to S.alpha4d (ops.js) and the simulation uses alpha4d. |
| `fable-61` (14 · STEM Cc·dE) | **PASS** (R6) | **PASS** (R7) | **PASS** (R11) | computeSTEM (js/sim.js ~l.377-393) and computeProbe (~l.326) build the probe at a single defocus, ignoring the chromatic focal spread (sim.focalSpread()). Fix averages probe intensity over a Gaussian defocus distribution. |
| `fable-78` (15 · magCal sign) | **PASS** (R4) | DECLINED | DECLINED | sim.fovA() and lorentz fovA() multiplied the nominal field of view by magCal (a pixel-size factor), contradicting the 'true/nominal magnification' label and camLCal convention. Now FOV = nominal/magCal; the lattice calibration fit is inverted to match. |
