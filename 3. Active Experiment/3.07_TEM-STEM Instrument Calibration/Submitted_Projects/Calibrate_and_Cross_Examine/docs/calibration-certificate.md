# Calibration certificate: the mystery-A instrument

Certificate CC-37-mysteryA-1, issued 2026-12-17, from code commit `61f6351` of this repository.

This is not an accredited calibration. It is written in the form ISO/IEC 17025 asks of a calibration certificate: the result
with its measurement uncertainty, the conditions, the metrological traceability, and the results before and after adjustment.
Uncertainties are evaluated as the GUM (JCGM 100:2008) describes. The aim is to make a digital twin's calibration as checkable
as an instrument's. Every number below is written by [`scripts/certificate.py`](../scripts/certificate.py) from `results/`.

## 1. Item, data and method

- **Item:** the instrument behind challenge 3.7's mystery-A data, as a TEM-view profile (tem-view-profile/1), 200 kV; uncorrected TEM, probe-corrected STEM.
- **Data:** a TEM focal series of gold on amorphous carbon (five images, nominal defocus −150 to −30 nm, 20 nm field), a
  selected-area diffraction pattern of gold (nominal camera length 1000 mm) and a HAADF-STEM image of SrTiO3 [001] (22 mrad,
  5 nm field), with Poisson noise of about 200 counts per pixel, as supplied by the organisers.
- **Method:** maximum likelihood by simulation: the Poisson deviance between each acquisition and TEM-view's rendering of it, TEM-view at commit 54f8bba through the organisers' kit, a fresh simulator process for every magnification. TEM-view's own calibration records (`calibrated.lattice` and `calibrated.rings`, in the
  schema TEM-view writes itself) are in the submitted profile, with these uncertainties, so TEM-view marks those values as
  measured from data.

## 2. Results

| Quantity | Value | Expanded uncertainty U (k = 2) | Measured from | Traceable to |
| --- | --- | --- | --- | --- |
| Spherical aberration Cs (`CsUnc`) | 2.32671 mm | ± 0.00017 mm | TEM focal series | nominal defocus series and 200 kV, taken as exact |
| Focal spread D (`focal_spread_A`) | 38.83 Å | ± 0.36 Å | TEM focal series | nominal defocus series and 200 kV, taken as exact |
| TEM illumination semi-angle (`convTEM`) | 0.1053 mrad | ± 0.0015 mrad | TEM focal series | nominal defocus series and 200 kV, taken as exact |
| Magnification calibration (`magCal`) | 0.9687058 | ± 0.0000073 | TEM focal series and HAADF-STEM together | SrTiO3 a = 3.905 Å and Au a = 4.0782 Å, through the image scale |
| Camera-length calibration (`camLCal`) | 1.047043 | ± 0.000047 | gold diffraction | Au a = 4.0782 Å, through the ring radii |
| Projector ellipticity (`ellip`) | 0.033909 | ± 0.000089 | gold diffraction | Au rings (circular by symmetry) |
| Ellipticity axis (`ellipAng`) | 24.075° | ± 0.075° | gold diffraction | Au rings |
| STEM effective source size (FWHM) (`sourceSize`) | 0.86227 Å | ± 0.00093 Å | HAADF-STEM | SrTiO3 column spacing and the 22 mrad probe |
| STEM scan aspect (`scanAspect`) | 1.039591 | ± 0.000039 | HAADF-STEM | SrTiO3 a = 3.905 Å (square lattice) |
| STEM scan shear (`scanShear`) | −0.6860° | ± 0.0021° | HAADF-STEM | SrTiO3 [001] (90° lattice) |

**Not determinable from these data:** Cc and dE separately. TEM-view uses them only through the focal spread D, and the
images are identical along the curve of constant D (README, prediction 1). The profile carries Cc 1.894 mm and dE
0.495 eV, the point on that curve with the best expected challenge score if both were drawn uniformly from the
allowed ranges; on the curve, 68 % of that probability lies between Cc 1.29 and
2.01 mm and dE 0.41 and
1.02 eV. Only D is certified.

## 3. Uncertainty budget

| Component | Type | Size for mystery-A | How it is evaluated |
| --- | --- | --- | --- |
| Counting statistics | A | the u above | curvature of the summed Poisson deviances, jointly for the seven parameters that share the magnification, and of the diffraction deviance for its three |
| Reference lattice parameters | B | 0 | exact by construction in the twin; on a real instrument the reference material's own uncertainty enters magCal and camLCal one to one |
| Nominal defocus and high tension | B | 0 | taken as exact, as stated with the data; an error in them passes into Cs and D |
| Numerical (optimiser, simulator) | B | not detectable | the synthetic validation below shows no error beyond the counting statistics, once the cache trap is avoided |
| Model fidelity | B | 0 | the data were made by the same twin; for a real instrument see section 6 |

So for mystery-A the combined standard uncertainty is the counting term alone, and U = 2u.

## 4. Validation of the stated uncertainties

Six synthetic instruments drawn at random from the allowed ranges were fitted blind. Over their 54 values, the error
divided by the stated u has a root-mean-square of 0.96; 36 lie within 1u (a normal distribution gives
68 %, here 67 %) and 54 within 2u (95 %, here 100 %).
The coverage claimed by U = 2u is therefore supported at the level six instruments allow. The same test of the first
version, before the cache trap was found, gave a root-mean-square of 4.8, with only 38 of
54 values within 2u and one magnification error 26 times its stated u: the validation is what
caught it.

## 5. Results before and after adjustment

The first answer (commit `d92f655`) was fitted with one long-lived TEM-view process, in which the image at a magnification
depends on what was simulated before (the cache trap in the README). The final answer was fitted again from scratch with a fresh
process for every magnification.

| Quantity | Before | After |
| --- | --- | --- |
| `CsUnc` | 2.32694 | 2.326709 |
| `convTEM` | 0.10539 | 0.105308 |
| `magCal` | 0.9688 | 0.968706 |
| `sourceSize` | 0.86248 | 0.86227 |
| `scanAspect` | 1.03965 | 1.039591 |

## 6. Use on a real instrument: known systematic effects, not applied

Our cross-examination calibrated data recorded by a twin with six pieces of physics TEM-view leaves out. If a real instrument
behaves like that, a calibration with TEM-view as shipped is biased by:

| Quantity | Bias | In units of U above |
| --- | --- | --- |
| `focal_spread_A` | +55 Å | 153 |
| `convTEM` | −0.10 mrad | 68 |
| `sourceSize` | +0.22 Å | 242 |
| `CsUnc` | +0.0062 mm | 36 |
| `magCal` | −0.000035 | 5 |
| `camLCal` | +0.000028 | 1 |
| `scanAspect` | +0.000062 | 2 |

These are far larger than the counting uncertainty for the coherence parameters, and negligible against the challenge's
tolerances for the geometry. The misfit shows it: with the biased twin, the deviance per pixel was 2.35 for the TEM series and 1.23 for STEM, against
1.001 and 0.997 here. A deviance per pixel clearly above what the noise
gives means the twin cannot reproduce the data, and its coherence values should not be reported.

## 7. Conditions of validity

Valid for TEM-view at commit 54f8bba with the organisers' kit patches, for the acquisition settings in section 1, and only if every
magnification is simulated in a fresh process (or with a TEM-view whose potential cache keys the full-precision pixel size).

## Annex: track B, the graphene microscope of challenge 2.2

Nion UltraSTEM 200, 100 kV, 30 mrad, HAADF from 80 mrad (Kalinin, Dyck, Jesse and Ziatdinov, *Science Advances* 7, eabd5084,
2021). Scale traceable to graphene's carbon–carbon distance of about 1.42 Å (Castro Neto et al., *Rev. Mod. Phys.* 81, 109, 2009);
both sources are checked by [`calib37/sources.py`](../calib37/sources.py) through Valency MCP Bond. Type A uncertainties are the
standard error of the mean over frames; the spread between frames is listed beside it because, for the scan geometry, it is the
quantity a twin would have to reproduce.

| Quantity | Value | Standard uncertainty u (mean over frames) | Spread between frames (sd) | Frames |
| --- | --- | --- | --- | --- |
| field of view (512 pixels) | 8.1074 nm | 0.0073 nm | 0.041 nm | 32 |
| pixel size | 0.15821 Å | 0.00014 Å | 0.0008 Å | 32 |
| scan aspect | 0.9625 | 0.0012 | 0.0068 | 32 |
| scan shear | −0.772° | 0.078° | 0.44° | 32 |
| carbon column width (FWHM) | 0.8072 Å | 0.0026 Å | 0.019 Å | 50 |
| Si/C Z exponent (integrated) | 1.3833 | 0.0064 | 0.045 | 50 |

Not evaluated (Type B): the uncertainty of the reference bond length itself and strain near the dopants; drift within each
33.5 s frame, which is part of the spread between frames; and any processing of the frames by their authors, which is not
described. The spread of the scan aspect between frames is about six times its standard uncertainty: the scan distortion
changes from frame to frame, so no single profile value represents this instrument. The profile is
[`trackb-graphene.profile.json`](../trackb-graphene.profile.json).
