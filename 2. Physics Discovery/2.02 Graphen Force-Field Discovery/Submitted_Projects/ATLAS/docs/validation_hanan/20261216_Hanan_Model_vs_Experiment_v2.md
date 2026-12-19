# Model vs Experiment — Si–C validation (ATLAS, Challenge 2.2)  
Author: Hanan Absike (Validation lead)  
Date: 2026-12-17 (updated from 2026-12-16)

## 1. Goal  
Validate the **equilibrium projected geometry** of the isolated Si–C₃ site using three independent sources: our QC-filtered STEM frames, the converged QE/PBE reference, and the GPAW cross-check. The STEM frames constrain projected equilibrium distances only; depth and stiffness require DFT/EELS/phonon/stretch-scan data and are reported separately.

Scope agreed with the team: isolated Si–C₃ sites far from holes; no edge modeling. SiC₄, edge sites and Si–Si pairs are reported as departures, not as failures of the Si–C pair curve.

---

## 2. Main validation table — isolated Si–C₃ site

Projection used throughout:

`d_proj = sqrt(r_3D^2 - Δz_neighbour^2)`

where Δz_neighbour is the vertical difference between Si and its three bonded C neighbours — **not** the Si height above the far graphene plane.

| Source | Si–C projected (Å) | Si–C 3D (Å) | Δz_neighbour (Å) | C–C (Å) | Role / status |  
|---|---|---|---|---|---|  
| **STEM strict SiC₃ (Daniel, frames 1–32)** | **1.593** (95% CI 1.569–1.617; 71 atoms / 103 sightings; σ=0.088 Å) | — | — | 1.422 | ✅ Experiment, QC-filtered; ±0.024 Å |  
| **STEM 3-C anchors (Hanan, qc_flags)** | **1.632 mean / 1.618 median** (21 sightings / 16 distinct sites) | — | — | 1.418 | ✅ Experiment, anchors; duplicates merged; 95% CI 1.60–1.67 Å |  
| **STEM anchors clean >5 Å from defects** | **1.598** (n=5; σ=0.079; 95% CI 1.50–1.70, ±0.098 t-dist; bootstrap 1.54–1.66) | — | — | — | ✅ Clean subset (wide CI) |  
| **QE PBE 4×4 (converged SiC₃ reference, src/validation/qe)** | **1.598** | **1.758** | **0.73** | — | ✅ DFT reference |  
| **GPAW PBE 4×4 (Ameyo/Juan Pablo)** | **1.597** | **1.766** | **0.755** | — | ✅ DFT cross-check |  
| **MACE-MP-0 (Daniel)** | 1.581 | 1.805 | 0.87 (height above far plane 1.54) | ~1.42 | ✅ ML potential |  
| **NequIP seeds 234 / 345 (Juan Pablo)** | **1.597 / 1.597** | **1.767 / 1.765** | **0.756 / 0.753** | ~1.42 | ✅ MLIP; tested on unseen QE (seed 123 detached out-of-plane, Δz=2.565 Å) |  
| **GPAW relaxed stretch + D-free Morse (Ameyo/Juan Pablo)** | **1.597** (`sqrt(1.7664² − 0.755²) = 1.5969`) | **1.7664** | **0.755** | 1.42 | ✅ DFT stretch fit: k=24.2 eV/Å² (relaxed; frozen 32.7), D≈5.3 eV (extrapolated; frozen 8.3), a=1.515 Å⁻¹, rms 0.30 meV |  
| **Morse (Report 3, old D=2.5 eV, illustrative)** | 1.590 using Δz=0.755; 1.627 if using far-plane 0.67 (not used) | 1.76 | 0.755 neighbour / 0.67 far plane | 1.42 | ⚠️ Superseded for curve shape by GPAW stretch D-free fit; kept only as historical/illustrative |

**Main conclusion:** the projected Si–C equilibrium distance at the isolated Si–C₃ site converges to **1.59–1.63 Å** across independent methods (QC-filtered STEM, QE, GPAW, NequIP, GPAW stretch fit). The STEM frames do **not** validate the depth D or stiffness k.

---

## 3. Stiffness / phonon / stretch — reported separately (not from the STEM frames)

| Observable | Frequency / fit | Effective k (eV/Å²) | Note |  
|---|---|---|---|  
| EELS, isolated Si in-plane vibration (Hage 2020) | **55 meV** | **~20** | Experimental reference |  
| GPAW local phonon (Si + 12 C, Juan Pablo) | **52.4 meV** | — | Full local fragment; matches Hage 2020 (52 meV), close to EELS 55 meV |  
| QE frozen-lattice scan (7-point fit) | **75.5 meV** | **~38** | QE-only, upper bound: C neighbours frozen |  
| GPAW in-plane scan (Ameyo) | dE(+0.24/-0.24 Å) = **0.90 / 1.30 eV** | **37.85** | Matches QE (0.92 / 1.33 eV; k=38.3 eV/Å²) |  
| NequIP seeds 234 / 345 vs QE (Juan Pablo) | k = 39.17 / 38.76 eV/Å² | **~39** | Matches QE k=38.3 eV/Å² without seeing QE data |  
| GPAW Si–C stretch, relaxed (Ameyo/Juan Pablo) | r0=1.7664 Å, a=1.515 Å⁻¹, rms 0.30 meV | **24.2** (bond curvature) | **D≈5.3 eV (extrapolated)**; frozen ref k=32.7 eV/Å², D≈8.3 eV, rms 0.24 meV |  
| MACE-MP-0 frozen lattice | **57.8 meV** | **~22.5** | MACE is softer than frozen DFT |  
| Old Morse D=2.5 eV, a≈1.7 Å⁻¹ | ~46.5 meV (28 amu Si, fixed C) | 14.5 | **Superseded** as stiffness/shape; illustrative only |

**Correction / update:** the old illustrative Morse (`k = 2a²D ≈ 14.5 eV/Å²`, `D = 2.5 eV`) gave ~46.5 meV and did not fit the GPAW stretch scan without shifting r₀ (1.735–1.751 Å vs true 1.766 Å). The **GPAW relaxed stretch scan + D-free Morse fit** gives:  
- `r0,3D = 1.7664 Å`  
- `k = 24.2 eV/Å²` (relaxed; frozen 32.7 eV/Å²)  
- `a = 1.515 Å⁻¹`, `rms = 0.30 meV`  
- `D ≈ 5.3 eV` (extrapolated; scan reaches ~1 eV, so quote D only as a range, 5–8 eV; frozen fit gives ~8.3 eV).

**Phonon note:** 75.5 meV is the **QE-only** frozen-lattice 7-point fit (upper bound; earlier 75.6 meV superseded). GPAW local phonon (Si + 12 C) = **52.4 meV** (matches Hage 2020, 52 meV; close to EELS 55 meV). In-plane GPAW/QE stiffness (~38 eV/Å²) is separate from the Si–C bond-stretch curvature (24.2 eV/Å² relaxed) and should be labeled separately.

---

## 4. Other structures — departures from the isolated Si–C₃ curve

| Structure | Model (Å) | STEM (Å) | Reference | Interpretation |  
|---|---|---|---|---|  
| **SiC₄ (double vacancy)** | 1.89 (MACE / DFT) | 1.864 strict (n=4) / 1.85 (Report 3) | Nieman 2017: ±0.2 Å out-of-plane, 0.22 eV lower than flat | Different site; not modeled by the isolated Si–C pair |  
| **Edge sites (2 C neighbours)** | — | ~1.71 median in QC edge class (not a validated bond length) | Chen 2016: pentagon Si–C 1.94 ± 0.10 Å (TEM), 1.93 Å (DFT) | Edge bonds elongate; pair potential does not apply; no edge modeling in this scope |  
| **Si–Si pairs** | 2.23–2.28 Å (MACE) | 2.15 Å (median) | — | Between Si and P ranges; different chemistry |

---

## 5. Caveats (must be stated honestly)

- **C–C 1.418 Å is a circular check:** the pixel scale 0.157 Å/px was derived from the C–C median itself. It verifies that the QC filter is unbiased, not that the absolute scale is correct. The absolute scale still depends on the organizers' confirmation of the field of view (8 nm vs 16 nm; 512-pixel crop hypothesis).  
- **STEM strict CI:** median 1.593 Å, 95% CI 1.569–1.617 Å from bootstrap by atom (71 tracked atoms, 103 sightings); per-sighting σ = 0.088 Å (±0.024 Å). This row carries the argument.  
- **STEM clean >5 Å:** mean 1.598 Å (n=5; σ=0.079 Å; 95% CI 1.50–1.70 Å, ±0.098 t-dist; bootstrap 1.54–1.66 Å). Wide CI; consistent with DFT but not a precise measurement.  
- **Anchor duplicates:** 21 anchor sightings correspond to 16 distinct sites (e.g. 3/9/14, 4/13/17, 5/26 are the same atom). Only 5 are >5 Å from holes and contamination (mean 1.598 Å). Overall anchors: 1.632 Å, 95% CI 1.60–1.67 Å.  
- **Δz definition matters:** the projection must use Δz_neighbour (Si relative to its 3 bonded C neighbours), not the Si height above the far plane. QE/GPAW give Δz_neighbour ≈ 0.73–0.755 Å. Report 3's 0.67 Å is a far-plane/literature value and gives a different projected length if misused.  
- **Depth D and stiffness k are not validated by the STEM frames.** For the GPAW relaxed stretch fit: r0=1.7664 Å, k=24.2 eV/Å², D≈5.3 eV (extrapolated; range ~5–8 eV), a=1.515 Å⁻¹, rms 0.30 meV. Frozen ref: k=32.7 eV/Å², D≈8.3 eV. The old illustrative Morse D=2.5 eV / k=14.5 eV/Å² is superseded.  
- **NequIP ensemble:** seeds 234 and 345 match QE geometry/stiffness (1.597 Å projected, Δz 0.753–0.756 Å, k ~39 eV/Å²), while seed 123 detached out-of-plane (Δz=2.565 Å) during relaxation; this shows why a 3-seed ensemble and the new stretch/out-of-plane training data (Ameyo/Juan Pablo) are needed.  
- **SiC₄, edge sites, and pairs are departures**, not failures of the curve: different local chemistry (see Chen 2016, Nieman 2017).  
- **Beam damage:** the frame series records the lattice being destroyed (intact graphene hexagons drop from 89% in frame 1 to 39% in frame 50). Only early frames and QC-filtered sites carry reliable equilibrium information; motion is not thermal.  
- **QE reference:** the converged SiC₃ reference is QE run in src/validation/qe (SiG2). Daniel's earlier `SiG_r2` run was cancelled and must not be cited as the final QE reference.  
- **Computational settings used for comparison:** PBE, 4×4 cell (31 C + 1 Si), a=2.467 Å, cell height 16 Å, 612 eV (45 Ry), 4×4×1 k-points, Marzari–Vanderbilt smearing 0.02 Ry (0.27 eV for QE; 0.01 Ry for GPAW), force threshold 10⁻³ Ry/bohr (0.0257 eV/Å); geometry agrees to 0.001 Å between QE and GPAW.  
- **Phonons / stretch:** GPAW local phonon (Si + 12 C) = 52.4 meV (matches Hage 2020, 52 meV; close to EELS 55 meV). QE frozen-lattice = 75.5 meV (upper bound). GPAW stretch relaxed k=24.2 eV/Å² (frozen 32.7); in-plane k≈38 eV/Å² (GPAW/QE). Stiffness is not from the STEM frames.

---

## 6. Literature references  
- Zhou et al., *Phys. Rev. Lett.* 109, 206803 (2012) — SiC₃ = sp³ (~0.5 Å out of plane); SiC₄ = planar sp²d.  
- Chen et al., *ACS Nano* (2016) — edge Si–C elongated: pentagon 1.94 ± 0.10 Å (TEM), 1.93 Å (DFT); near-edge substitutional height 1.20 Å.  
- Nieman et al., *J. Chem. Phys.* (2017) — SiC₄ corrugated ±0.2 Å.  
- Hage et al., *Science* 367, 1124 (2020) — Si in-plane vibration 55 meV (52 meV for 13-atom fragment).  
- Kalosakas et al., *J. Appl. Phys.* 113, 134307 (2013) — C–C Morse parameters.  
- Report 3 (Elena Polyakova, ATLAS) — initial Morse Si–C parameters (illustrative; superseded by GPAW stretch D-free fit).

---

## 7. Files (Drive: Validation_DFT_MLIP/Hanan/)  
- `20261215_Hanan_Validation_Summary_v1.pdf` (3 slides) — **superseded; do not use for the final table**  
- `20261215_Hanan_Morse_Validation_v1.png` — **superseded; old far-plane 0.67 Å projection, do not use**  
- `20261216_Hanan_SiC3_Morse_Validation_v2.*` / `..._v2.csv` / `..._v2.ipynb` — **superseded by v3/v4**  
- `20261216_Hanan_SiC3_Morse_Validation_v3.png` — **superseded by v4**  
- `20261216_Hanan_SiC3_Morse_Validation_v3.pdf` — **superseded by v4**  
- `20261216_Hanan_SiC3_Morse_curve_v3.csv` — **superseded by v4**  
- `20261216_Hanan_SiC3_validation_points_v3.csv` — **superseded by v4**  
- `20261216_Hanan_SiC3_Morse_Validation_v3.ipynb` — **superseded by v4**  
- `20261216_Hanan_Model_vs_Experiment_v2.md` (this file)  
- `20261216_Hanan_Literature_Summary_v1.csv` (JSON parse)  
- `20261216_Hanan_Valency_Zhou_Chen_notes_v1.md` (literature notes)  
- `20261216_Hanan_Literature_extraction_notebook_v1.ipynb`  
- `20261217_Hanan_SiC3_Morse_Validation_v4.png` (final figure: GPAW relaxed stretch + D-free Morse + projected comparison)  
- `20261217_Hanan_SiC3_Morse_Validation_v4.pdf` (final figure, vector PDF for report)  
- `20261217_Hanan_SiC3_Morse_curve_v4.csv` (final curve data: Morse D-free fit)  
- `20261217_Hanan_SiC3_validation_points_v4.csv` (final validation points with exact CIs)  
- `20261217_Hanan_SiC3_Morse_Validation_v4.ipynb` (final notebook)  
- *(Input from Ameyo/Juan Pablo)*: `20261217_Ameyo_SiC3_stretch_table_v1.csv`, `20261217_Ameyo_SiC3_stretch_fit_freeD_v1.json`