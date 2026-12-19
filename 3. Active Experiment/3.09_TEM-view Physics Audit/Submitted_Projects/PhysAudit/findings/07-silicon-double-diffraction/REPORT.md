# Finding 07 · Silicon diffraction misses the 002 intensity from multiple scattering

**Team** TEAM ONE

**TEM-view commit** `54f8bba11a448ea0872020695580ede2923d27b8`

**Discovery** Fable 5.2, [registration H10 and submitted program at tool record 43](../../results/native/fable.json). The model wrote a Bloch-wave solver. We independently checked its conclusion with a real-space multislice calculation and measured the pattern without fitting spot positions.

## Reproduce

Run `python repro.py` with the project environment. This uses the public kit and CPU abTEM. The following short check shows where to look on the default 256 × 256 camera.

```python
import numpy as np
import temview_kit as tk
t = tk.connect()
t.set(mode="diff", specimen="si", kV=200, thickness_nm=20,
      camera_length_mm=1000, realistic=False)
t.set(zone_axis=[1, 1, 0])
s = t.acquire()
p = s.arrays["pattern"]
d = 1 / (5.431 * s.meta["calibration"]["k_per_px_invA"])
print(t.state()["specimen_name"], "002 offset in pixels", 2*d)
print("002 and 111 maxima", p[125:131,178:185].max(), p[87:94,151:158].max())
```

The [full replay](repro.py) integrates Friedel pairs rather than comparing maxima. It constructs 002 directly from the lattice and camera calibration. The 111 family and a non-lattice position are controls. The 220/111 ratios at 20, 50 and 100 nm are 0.895, 0.503 and 0.106 on the 1,000 mm camera with a three-pixel integration radius. This is a selective loss of intensity, not a blank camera.

## What should happen

The two diamond sublattices cancel for 002 in single scattering. A beam can reach the same reciprocal-space point by scattering first through (1,−1,1) and then (−1,1,1). The corresponding amplitudes do not share that cancellation. At exact [110] incidence the two paths are available. This argument alone gives no intensity. [Valency's paper on weak reflections](https://pubmed.ncbi.nlm.nih.gov/12895487/) cautions that some nominally forbidden spots remain weak in thick crystals. Quantitative calculations are essential here.

| Thickness | TEM-view, 1,000 mm and 3 px | Fable Bloch waves | Independent abTEM |
|---|---:|---:|---:|
| 20 nm | 0.000143 | 0.209 | 0.231 |
| 50 nm | 0.000211 | 2.27 | 8.70 |
| 100 nm | 0.000475 | 4.19 | 5.82 |

Entries are dimensionless mean integrated intensity ratios $I_{002}/I_{111}$. The references differ in scattering factors, projected potential, thickness rounding and thermal treatment. Their disagreement at 50 nm makes a precise target unwarranted. Both predict ratios orders of magnitude larger than the export. We use a deliberately broad factor-of-ten acceptance band.

![Measured and multislice intensity ratios](figure.png)

**Independent controls.** For the periodic orthorhombic cell with axes [1 −1 0], [0 0 −1], [1 1 0], the reciprocal FFT indices of 002 and 111 are (0, ±2) and (±1, ±1). The static perfect-crystal calculation uses a 200 keV plane wave, Lobato potentials, integer repeats and no absorption. Actual thicknesses are 19.97, 49.92 and 99.85 nm. Changing from 128² to 192² sampling and four to eight slices per repeat changes the ratio by under 4%. The fine grid retains 97.9–99.6% of incident intensity. This checks numerical stability in this model, not absolute accuracy for real foils. The model's Bloch calculation used a separate scattering-factor parameterization and tested two reciprocal cutoffs.

The nine kit patterns cover camera lengths of 750, 1,000 and 1,300 mm. Each is integrated at radii of 3, 5 and 7 pixels with a local background. All 27 ratios are below 0.00076. Even the shortest camera places 002 over 40 pixels from the central beam. All integration annuli fit inside the detector. See [measurements and grid checks](data.json).

## How much it matters

At 20 nm both independent calculations put 002 at roughly one fifth the strength of 111. TEM-view gives about one seven-thousandth at the central setting. A student could infer that a single-scattering extinction survives in a thick, on-axis crystal. Thickness inference or diffraction training data based on these relative intensities would be misleading. The claim is specific to this geometry and idealized elastic references.

## Suggested fix

At `js/sim.js:428–460`, `computeDiff()` uses a single projected transmission, then weights Fourier intensities by a scalar excitation envelope. That attenuation cannot transfer amplitude through intermediate beams. The [separate research patch](../../patches/07-silicon-double-diffraction.patch) adds periodic zero-order Laue-zone propagation for ideal on-axis silicon crystals in the ⟨100⟩ and ⟨110⟩ families. It uses the crystal basis and silicon scattering factors, alternating phase and propagation steps before applying the existing selected-area aperture and camera sampling. The other geometries retain the old approximation.

Run `python repro.py --check-fix` to compare all 27 integrations against the saved independent reference. The central 002/111 ratios become **0.213, 2.31 and 4.33** at 20, 50 and 100 nm. The correction uses the same scattering-factor assumptions as Fable's Bloch model, so comparison with abTEM is the independent check. It ignores absorption and higher-order Laue zones, approximates the slab as laterally periodic and has only been checked quantitatively for the tested silicon zones. It is a scoped demonstration, not a general dynamical diffraction solver. This patch was written separately from the Claude repair trials.

[Additional verification](../../results/native/independent_patches.json) replays the locked model programs unchanged. At 200 kV Fable’s mean log discrepancy fell from −3.73 to +0.012 decades. A second calculation at 300 kV, 15–40 nm, normalizing 002 by the summed 111 and 220 intensities, went from −2.38 to −0.047 decades. The near-zero [001] control and all 107 prior checks passed with this patch alone.
