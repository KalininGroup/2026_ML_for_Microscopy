# Draft issues for TEM-view ("Twin vs. reality discrepancy" template)

Ready to paste into <https://github.com/Advanced-EM/TEM-view/issues> with the "hackathon" and "twin-fidelity" labels. The "reality"
here is a reference, not a microscope: TEM-view with the six physics fixes from our 3.9 audit
(<https://github.com/tammy357/microscopy-challenge-3.9/tree/main/fixes>), each argued there from published work or a multislice
calculation. Everything below reproduces with this repository (`calib37/crossexam.py`).

---

## 1. A calibration of the focal spread and illumination angle absorbs the atom-weight error

**What disagrees.** Calibrating the challenge-1 TEM focal series (gold on carbon, 200 kV, 20 nm field, pixel 0.89 Å) with TEM-view
as shipped, on data recorded by the reference twin with a known profile: focal spread 93.7 Å instead of 38.8 Å (×2.4), and convTEM
0.005 mrad (the lowest allowed) instead of 0.105 mrad. Cs is barely affected (2.332 against 2.327 mm). The fit cannot reach the noise
level: Poisson deviance per pixel 2.36, against 1.00 when the twin fits its own data.

**Data and settings.** The challenge-1 acquisition settings of `mystery-A` (`README.json` of the kit), recorded by TEM-view at commit
`54f8bba` with fix 01 of the 3.9 audit (atoms keep their weight when widened by heat or by coarse pixels), Poisson noise at 200 counts
per pixel.

**Twin settings and profile.** `results/mystery-A.profile.json` of this repository is the true profile; `python -m calib37.crossexam
generate --root <twin with fix 01>` records the data and `python -m calib37.crossexam fit --tag fix01` calibrates it.

**Evidence.** `results/crossexam_fix01.json` and `results/crossexam.json` (all six fixes); the figure `docs/crossexam.png`.

**Likely cause.** At coarse pixel sizes the shipped twin gives atoms extra scattering weight (finding 1 of the 3.9 audit), so its
images carry more high-frequency contrast than the reference. Fitting real data, it compensates with a larger focal spread and a
smaller illumination angle, the two parameters that damp high frequencies.

---

## 2. The STEM source size absorbs the chromatic blur the probe leaves out

**What disagrees.** Calibrating the challenge-1 HAADF image of SrTiO3 (200 kV, 22 mrad, probe corrected, 5 nm field) with TEM-view as
shipped, on data from the reference twin: source size 1.086 Å instead of 0.862 Å (+0.22 Å, more than twice the challenge's
tolerance), with a deviance per pixel of 1.23 instead of 1.00. Scan aspect, shear and magnification are unaffected (within a tenth of
the tolerance).

**Data and settings.** As above, HAADF-STEM of SrTiO3 [001], recorded with the reference twin.

**Twin settings and profile.** As above; the single-fix runs separate the causes (`results/crossexam_fix04.json`,
`results/crossexam_fix05.json`).

**Evidence.** `results/crossexam.json` and the single-fix files.

**Likely cause.** TEM-view's STEM probe ignores the energy spread and Cc (finding 4 of the 3.9 audit), so a real probe's chromatic
blur can only be explained by a larger source.

---

## 3. Real Si-doped graphene at 100 kV: voltage, detector, sharpness and Si/C contrast

**What disagrees.** On the real HAADF video of Si-doped graphene shipped for challenge 2.2 (Nion UltraSTEM 200, 100 kV, 30 mrad,
HAADF from 80 mrad), measured with the same code on the real frames and on TEM-view's own Si-doped graphene at the same pixel size:

- TEM-view cannot simulate 100 kV (80, 200 or 300 kV only), a usual voltage for 2D materials.
- Its HAADF inner angle is always three times the convergence angle (80 mrad at 30 mrad cannot be set).
- Carbon columns: 0.807 ± 0.019 Å wide in the real frames; at least 0.86 Å in TEM-view at any source size,
  down to 0.05 Å (80 kV stand-ins scaled by the wavelength ratio, with the probe or the detector matched).
- Si over C brightness: 3.2 (Z exponent 1.38 ± 0.04, 842 Si atoms) in the real frames;
  4.4 to 4.5 (exponent 1.71 to 1.74) in TEM-view.
- Scan distortion: aspect 0.9625 ± 0.0068 and shear -0.77 ± 0.44° from frame to frame (33.5 s frames),
  more than the challenge's tolerances; a profile holds one value of each.

**Data and settings.** `3DStack13-1-exp.npy` and `3DStack13-1-coord.npy` from challenge 2.2 (Kalinin, Dyck, Jesse and Ziatdinov,
Sci. Adv. 7, eabd5084, 2021). Note for the dataset too: graphene's bonds put these 512-pixel frames at 0.1582 Å per pixel,
an 8.1 nm field, not the 16 nm stated in the challenge notebook.

**Twin settings and profile.** `python -m calib37.trackb` (real frames) and `python -m calib37.trackb_twin` (TEM-view, specimen
`gr`, kV 80, corrector on, HAADF, the default profile with source sizes 0.05 to 1.2 Å).

**Evidence.** `results/trackb.json`, `results/trackb_twin.json`, `docs/trackb.png`.

**Literature.** Treacy (Microscopy and Microanalysis, 2011, doi:10.1017/S1431927611012074) found that measured ADF exponents of light
atoms, including Krivanek et al. (Nature 464, 571, 2010), fall below the elastic-scattering prediction, and proposed inelastic
scattering into the detector as the cause. The real exponent here (1.38) is lower than TEM-view's (1.71 to 1.74), which fits that
picture; whether TEM-view's HAADF signal includes an inelastic part is worth checking.

---

## 4. In one session, an image can depend on what was simulated before (bug report, not a discrepancy)

**What happens.** In one TEM-view session, simulating the same TEM focal series at magCal 0.94367 gives a different image depending on
which magnifications were simulated earlier. Sweeping magCal upwards in steps of 2e-5 around a known true value, the images (and so any
fit to data) change in jumps about 1.1e-4 apart and stay frozen in between; with a fresh session for every value the same sweep is
smooth, with its minimum at the true value. The largest difference between the two, at the same settings, is a Poisson deviance of
about 3000 on five 224 × 224 images. For STEM (5 nm field) the jumps are about 4.5e-4 apart.

**Settings.** TEM-view at commit `54f8bba` through the hackathon kit: TEM, gold, 200 kV, 20 nm field, the five challenge-1 defoci.
`python scripts/cache_demo.py` in this repository reproduces it in about two minutes (`results/cache_demo.json`, `docs/cache.png`).

**Cause.** `maps()` in `js/sim.js` keys its cache of projected potentials with `opts.dx.toFixed(4)`. The pixel size is
`fov · 10 · magCal / 224` Å, so magnifications within about 1.1e-4 of each other (at a 20 nm field) share a key, and the first one to
be simulated sets the potential that all the others reuse. Ordinary use never notices, because the field-of-view control moves in large
steps. Calibration does: a magnification calibration changes magCal by tiny amounts, and a local optimiser then stops on whichever
step edge it meets, and other parameters (convTEM above all) bend to match the wrong field.

**Suggested fix.** Use the full-precision pixel size in the key (for example `opts.dx.toPrecision(12)`), or round the pixel size
itself before building the potential, so that every caller sees the same deterministic image for the same settings. Until then, a fresh
session for every magnification avoids it, which is what `calib37/twin.py` does.
