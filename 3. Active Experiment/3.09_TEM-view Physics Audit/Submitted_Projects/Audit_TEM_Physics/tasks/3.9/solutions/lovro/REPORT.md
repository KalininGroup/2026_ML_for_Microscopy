# TEM-view physics audit (challenge 3.9 / TEM-view challenge 4)

**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8` (with the kit's patch applied)
**Reproduce everything:** `python probe2.py`, `python f_dw.py`, `python fe_check.py`, `python figures.py` (each runs in under a minute; `env.py` points at the kit).

findings `findings.png` (not in this checkout)

Five findings, ordered by physical significance. Each one has a few-line reproduction, the physics that says what
should happen, how big the error is, and where in the code it lives.

---

## Finding 1: the HAADF signal does not depend on specimen thickness or on camera length

### Reproduce
```python
import temview_kit as tk
tem = tk.connect()
for t in (2, 10, 40, 80):
    tem.set(mode="stem", specimen="sto", corrector=True, fov_nm=5, convergence_mrad=22, detector="haadf", thickness_nm=t)
    I = tem.acquire().arrays["image"]; print(t, I.mean(), I.max())
# -> 0.05979 0.33223 for every thickness (bit-identical images)
for L in (300, 1000, 4000):
    tem.set(camera_length_mm=L); print(L, tem.state()["detector_mrad"], tem.acquire().arrays["image"].mean())
# -> detector stays at [66, 200] mrad and the image is unchanged
```
| specimen | 2 nm | 10 nm | 40 nm | 80 nm |
|---|---|---|---|---|
| SrTiO3 (mean HAADF) | 0.05979 | 0.05979 | 0.05979 | 0.05979 |
| Si | 0.0847 | 0.0801 | 0.0769 | (falls) |
| Au on C | 0.0438 | 0.0589 | 0.1073 | (rises, sub-linear) |

### What should happen
For thin specimens HAADF is incoherent Rutherford-like scattering: the signal grows linearly with the number of atoms
in the column, I ∝ t·Z^n (Pennycook & Jesson, *Ultramicroscopy* 37, 14 (1991)); with channelling it then grows
sub-linearly and saturates over tens of nm (LeBeau et al., *PRL* 100, 206101 (2008), absolute-scale STEM). It
**never** stays exactly constant, and for Si it does not fall. The detector's collection angles are its radii divided
by the camera length: θ = r/L, so a 4× longer camera length divides the inner angle by 4 and moves the image from
HAADF towards LAADF/ABF contrast. That is how operators choose between Z-contrast and strain contrast.

### Why it happens
`js/sim.js`, STEM image (≈ line 399–404): the high- and low-angle maps are each **divided by their own maximum**
(`maps.zHi[i] / mh`, `maps.zLo[i] / ml`) before mixing. For a uniform crystal the thickness is a global factor of
the map and cancels. The detector angles `S.detIn/S.detOut` are set directly in mrad and never derived from `S.camL`
(only the profile's `camLCal` enters, `f = clamp((detIn/camLCal/alpha − 1)/2, 0, 1)`).

### How much it matters
- Thickness mapping and quantitative (absolute-scale) HAADF are impossible in the twin; wedge specimens show no
  thickness contrast in HAADF. Students learn that HAADF intensity is a pure Z-map, independent of t.
- Any atom-counting or Z-quantification exercise on the twin is meaningless.
- Changing camera length in STEM, the standard way to tune the detector, does nothing.

### Suggested fix
Keep an absolute scale: normalise by the incident dose and a per-element cross-section σ_HAADF(Z, θ_in, θ_out)
(e.g. ∝ Z^n with n from 1.6 to 2 depending on θ_in), not by the image maximum. Let `detIn/detOut` follow
`r_det / (camL·camLCal)` for a fixed physical annular detector, with presets setting the camera length.

---

## Finding 2: the Debye–Waller factor in diffraction is fixed (B = 0.4 Å²) for every element and temperature

### Reproduce
```python
for holder, T in (("ln2", 90), ("room", 293)):
    tem.set(mode="diff", specimen="au", camera_length_mm=1000, holder=holder, temperature_K=T)
    P = tem.acquire().arrays["pattern"]   # integrate rings: see f_dw.py
```
| Au ring | 111 | 200 | 220 | 311 | 222 | 400 | 331 | 422 |
|---|---|---|---|---|---|---|---|---|
| twin I(96 K)/I(293 K) | 0.979 | 0.986 | 0.985 | 0.997 | 1.027 | 1.034 | 1.081 | 1.053 |
| Debye model | 1.038 | 1.051 | 1.104 | 1.146 | 1.160 | 1.219 | 1.265 | 1.345 |

### What should happen
I_hkl ∝ exp(−2B s²) with B = 8π²⟨u²⟩. For Au (Θ_D = 165 K) the Debye model gives B = 0.63 Å² at 293 K and
0.22 Å² at 96 K, so cooling raises the 422 ring by 35 % and the 111 ring by 4 %. The twin's changes (−2 % to +8 %)
come only from the real-space atom-width blur and are not even monotonic in g.

### Why it happens
`js/physics.js` line 126: `fElec(Z, s) = (…) * Math.exp(-0.4 * s * s)` is used in `structF` for every element,
whatever the holder temperature; the temperature-dependent `u2r` (`holder.js`) only reaches the image-mode maps.

### How much it matters
Cryo vs room-temperature or in-situ heating diffraction (a selling point of the holders in the twin) shows no
thermal damping of high-order rings; any Debye–Waller or temperature measurement from ring intensities is wrong by
up to 30 %. Au's real room-temperature B (0.63 Å²) is 60 % larger than the fixed 0.4 Å².

### Suggested fix
Pass `B(T, element) = 8π² ⟨u²⟩(T)` (Debye model with per-element Θ_D, or tabulated values) into `fElec` from
`sim.thermal()`, which already computes `u2r`.

---

## Finding 3: the electron scattering factors are off by up to 2× and have the wrong shape

### Reproduce
`python fe_check.py` compares `fElec` (js/physics.js:126) with the Lobato (2014) parametrization in abTEM.

| element | s = 0 | 0.2 | 0.3 | 0.5 | 1.0 | 1.5 Å⁻¹ |
|---|---|---|---|---|---|---|
| C: twin / Lobato | 0.56 | 0.83 | 1.09 | 1.40 | 0.63 | 0.32 |
| Ti | 0.47 | 0.99 | 1.26 | 1.41 | 0.63 | 0.34 |
| Sr | 0.49 | 1.16 | 1.47 | 1.57 | 0.64 | 0.35 |
| Au | 1.11 | 1.46 | 1.66 | 1.66 | 0.69 | 0.37 |

(Lobato has no Debye–Waller damping; with the same exp(−0.4 s²) the high-s ratios become 0.84, 0.82, 0.86, 0.92.)

### What should happen
Tabulated factors (Doyle–Turner, Peng, Kirkland, Lobato) agree with each other within a few percent and obey the
Mott–Bethe limit f_e → 0.02393 (Z − f_x)/s². The twin's form `0.3 Z^0.8 e^{−3.5 s²} + 0.0239 Z/(s²+1)` halves
f_e(0) for light and medium elements and inflates it 1.5–2× at s = 0.3–0.5, where the first rings of most crystals
sit.

### How much it matters
Kinematic ring/spot intensities: the ratios between low- and high-order reflections are off by tens of percent,
so structure identification by intensities (challenge 3 data, phase ID) carries a model error. The extinction
distance is calibrated to one point (Au 111 ≈ 18 nm, `physics.js:137`), so ξ_g for other reflections and other
elements inherits the error.

### Suggested fix
Use a standard parametrization (Lobato 5-term or Kirkland 3+3, ~10 numbers per element; abTEM's tables are MIT
licensed) times exp(−B(T) s²).

---

## Finding 4: `acquire()` returns noise-free images at any dose, even with `realistic=True`

### Reproduce
```python
for real in (False, True):
    for dose in (1, 40, 400, 4000):
        tem.set(mode="tem", specimen="au", fov_nm=20, defocus_nm=-100, dose=dose, realistic=real)
        a, b = tem.acquire().arrays["image"], tem.acquire().arrays["image"]
        print(real, dose, a.mean(), a.std(), abs(a - b).max())
# -> identical numbers for all 8 rows, and two acquisitions differ by exactly 0
```

### What should happen
At 1 e/Å² and 0.89 Å pixels, each pixel receives 0.8 electrons; the shot noise (1/√N ≈ 112 %) dominates the 41 %
phase contrast. Dose is the one parameter that decides what can be measured (low-dose cryo-EM, beam-sensitive
materials). The kit's own mystery data add Poisson noise externally (200 counts per pixel), which shows the
designers expect it.

### How much it matters
Any script that studies dose (dose-efficient alignment, CTF fitting vs dose, the dose series of challenge 1.9) gets
perfect images from the API and draws wrong conclusions; the challenge-2 alignment budget is easier than on a real
instrument because every acquisition is noise-free.

### Suggested fix
In `collectData` (`js/export.js`), when `realistic` is on (or always, for detector images) draw Poisson counts
with λ = image × dose × pixel area × DQE-weighted gain, as the live view already does for EELS and ED frames
(`sim.js` uses `P.poisson` there).

---

## Finding 5 (minor): focal-spread formula and input validation

- `profile.js:focalSpread` multiplies the lens-current term 2ΔI/I by the relativistic factor
  (1 + eV/mc²)/(1 + eV/2mc²), which belongs only to the energy terms (ΔE/E and ΔV/V). At 200 kV it overstates the
  lens-current contribution by 16 %.
- Cc and dE enter **only** as their product in the focal spread (no EELS zero-loss data in a TEM calibration), so
  a TEM focal series cannot separate them. Our challenge 3.7 fit shows the resulting degeneracy explicitly; the
  calibration UI should say so, or ask for a ZLP spectrum.
- `tem.set(holder="heating")` (a typo for `"heat"`) crashes with
  `Cannot read properties of undefined (reading 'kick')` instead of listing the valid holders.

---

## What we checked and found right
- STEM probe FWHM vs convergence angle matches the Airy value 0.514 λ/α within 1 % at 10–22 mrad
  (`probe2.py`); at 30 mrad it is 10 % larger, as expected from residual higher-order aberrations.
- Spatial and temporal coherence envelopes in `sim.lensWave` have the textbook form
  (exp(−½π²λ²Δ²k⁴), exp(−(πα/λ)²(Δf λk + Cs λ³k³)²)), and the information limit is (πλΔ/2)^½.
- Diffraction projector ellipticity and STEM scan distortion act as documented; we recovered both blind in 3.7.

---

## Evidence table: global normalization vs within-image contrast (`python probe4.py`, 16 Dec)

Finding 1 mixes two different claims. Here they are measured separately on the same frames:
* **global level:** mean and maximum of the frame, which an absolute-scale measurement needs;
* **within-image contrast:** p95/p5, the bright-column to dark-background ratio, which atom counting and Z
  contrast inside one frame need.

| HAADF, 5 nm field | 2 nm | 10 nm | 40 nm | 80 nm | Global level | Within-image contrast |
|---|---|---|---|---|---|---|
| SrTiO₃ mean / max | 0.060 / 0.332 | same | same | same | **frozen** | **frozen** (10.59 at every thickness; images are bit-identical) |
| Si mean / max | 0.085 / 0.609 | 0.080 / 0.609 | 0.077 / 0.609 | 0.076 / 0.609 | max frozen, mean drifts slightly | **changes**: 29.5 → 36.8 → 44.2 → 48.5 |
| Au on C mean / max | 0.044 / 0.340 | 0.059 / 0.358 | 0.107 / 0.439 | 0.155 / 0.579 | **changes** | **changes**: 80 → 22 → 8.4 → 6.8 |
| SrTiO₃, camera length 300 / 1000 / 4000 mm | 0.060 / 0.332 each | | | | **frozen** | **frozen** (10.59); detector stays 66–200 mrad |

What survives of Finding 1, claim by claim:
1. **Global normalization (max-normalized maps).** This removes the absolute thickness scale for the uniform
   crystals SrTiO₃ and Si: the maximum is fixed to 4 digits. It does not explain everything. Si still changes its
   column/background contrast with thickness, so thickness does reach within-image contrast for Si.
2. **SrTiO₃ is a separate, stronger failure.** Its within-image contrast is also exactly constant from 2 to 80 nm.
   Real HAADF column/background contrast changes with thickness through channelling and background scattering.
   So for SrTiO₃, thickness has no effect at all, which normalization alone can't explain.
3. **Au on C is not frozen.** Particle and support mix differently as thickness changes, so both the level and the
   contrast move. Here the thickness claim of Finding 1 is wrong and should be dropped for Au on C.
4. **Camera length is a separate finding, not normalization.** Detector angles stay at 66–200 mrad whatever the
   camera length, so both the level and the contrast are unchanged. This holds whatever the image scaling.

Recommended rewrite of Finding 1, as three separate claims:
* (a) the absolute HAADF scale is normalized away for uniform crystals;
* (b) SrTiO₃ HAADF ignores thickness completely, including within-image contrast;
* (c) camera length doesn't set the detector angles.

The equal-column 8.21% check from review 32 belongs with (a)/(b) as a within-image test.
