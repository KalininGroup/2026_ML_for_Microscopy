# Data

## The challenge data set

| | |
|---|---|
| Owner | Quantum Design USA (Jeff Gardiner, Satyam Ladva); FusionScope measurements |
| Source | Dropbox folder linked on Miro card 1.22 and in the challenge README: https://www.dropbox.com/scl/fo/6orwbrak4x9rzu7ra9oow/AO_6vu6x-vV7Pq35u73GOyw?rlkey=rp8pf744c1x9i0fmv44z8eymk&st=3j72kxb2&dl=0 |
| Description | https://github.com/KalininGroup/2026_ML_for_Microscopy (folder `1. Data Analysis & Reconstruction/1.22_Find It, Measure It: AI-Guided Correlative Microscopy`, commit `1f534a229ef7a149782220b2094428c85e434ff6`): `1.22_README.md` and `Find_It_Measure_It_Challenge_Summary.pdf` |
| Licence | none stated in the package. Sharing of derived material is covered by the sponsor's approval in the next row |
| Sharing | Quantum Design approved the public sharing of derived images, figures, plots and processed numerical arrays from all supplied channels (SE, BSD, AFM, EDS). The original data files are not part of this repository: use the official download above |
| Location | `data/raw/` of the checkout (git-ignored). `fusionscope_challenge.zip`, 705,527,304 bytes, SHA-256 `a7d002b980aff8901a7e37839103cdb82cb6049bf1d7ddb40589baba1d6ae91c`; unpacked next to it (about 1 GB) |

Contents as described by the sponsor: three sample
folders (brass, PS/LDPE polymer, Nb3Sn wire) with open-format image and array exports,
previews, JSON metadata sidecars (channel units, dimensions, scan regions, coordinates,
acquisition details), and the original FusionScope `.fsexp` experiments as optional companions.

## Inventory (file counts)

The download holds three archives dated 2 December 2026, each with `README.md`,
`Challenge_Summary.md`, a notebook, `data/<Sample>/` and `metadata/`.

| Sample | Folder | Size unpacked | Files by type |
|---|---|---|---|
| Brass | `FusionScope_Hackathon_Brass_Dataset_20261202/` | 340 MB | 35 json, 24 tif, 17 png, 14 npy, 3 md, 2 fsexp, 1 ipynb |
| Polymer | `FusionScope_Hackathon_Polymer_Dataset_20261202/` | 350 MB | 56 json, 50 tif, 10 npy, 3 md, 2 png, 1 fsexp, 1 ipynb |
| Wire | `FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths/` | 310 MB | 19 json, 17 tif, 4 md, 2 fsexp, 1 webp, 1 ipynb |

The three archives carry the same `README.md` and `Challenge_Summary.md`.

## What is in the arrays (read with numpy and tifffile; shapes are rows x columns)

| Sample | Field | Channels |
|---|---|---|
| Brass | `SEM_BSD_AFM/`, SEM grid 1000 x 1000 | SE image (15 kV), four BSD quadrants (NE, NW, SE, SW), BSD composition (raw, processed), BSD shape-from-shading height in um (raw has NaNs, processed is complete) |
| Brass | AFM, 500 x 500 | height trace and retrace, as acquired and processed (um; processed spans about -0.39 to +0.13); each also resampled to the SEM grid (`*_feature_aligned_to_sem`, NaN outside the AFM field: 1.725 SEM pixels per AFM pixel, translation anchored on the inclusion, no rotation) |
| Brass | `EDS/`, 90 x 90 | spectral cube 90 x 90 x 2048 counts with energy axis, Cu and Zn maps (also on the SEM grid), one point spectrum (4096 channels) |
| Polymer | `fine_area/`, SEM grid 1000 x 1000 | SE at 7.5 and 15 kV, four BSD quadrants, BSD composition and height; AFM topography 500 x 500 (trace, retrace, processed); FIRE topography, stiffness, adhesion, error 500 x 500 (uncalibrated); EDS cube 90 x 90 x 2048 with live time and count rates, 12 element maps |
| Polymer | `broad_area/` | SE, four BSD quadrants, BSD composition and height (1000 x 1000); AFM topography and FIRE stiffness and adhesion (500 x 500) |
| Wire | `AFM_SEM_EDS/` | SE 60 um (4000 x 4000) with Cu, Nb, Sn, Ta maps (1000 x 1000, scaled 0 to 1); AFM topography 60 um and 20 um, AFM phase 20 um (500 x 500); SE 700 um overview (1000 x 1000) with C, N, O, Al, Si, Cu, Nb, Sn maps. No BSD, no spectral cube. (The AFM file labelled 60 um is a 20 x 20 um scan: see the corrections below) |

Limits the sponsor states: the registration in the sidecars places scans but is not certified
pixel by pixel; EDS maps are signal values, not concentrations; SE and BSD values are instrument
signal without physical units; saved heights are comparative, not height standards.

The saved height files in the package carry "shape_from_shading" in their names (brass,
polymer fine area).

## Corrections to the inventory found by measurement (`scripts/register_extra.py`)

- **Wire, `afm_topography_retrace_60um_500px.tif`:** the sidecar says 60 um; the map covers
  about 20 um, the same area as `afm_topography_retrace_20um_500px.tif` (pixel for pixel
  r = 0.89 between the two files). There is no 60 um AFM map in the package. The 20 um footprint
  lies about (-19.4, -6.7) um (rows, columns) from where the sidecar coordinates put it.
  The physical size to use is 20 x 20 um.
- **Wire, EDS maps:** offset from the SE image by (0.60, 1.44) um.
- **Brass, EDS field:** offset from the SEM frame by about (1.8, 4.3) um against the stored
  coordinates (known to about 0.7 um).
- **Polymer fine area, `sem_se_15kV.tif`:** no spatial structure in common with the 7.5 kV SE
  image or the BSD channels at any shift; the 7.5 kV image is used as the SE channel there and
  is offset from the BSD frame by (4, -12) SEM pixels.
  The 15 kV image is treated as a separate measurement and is not aligned with the others.
- **Polymer fine area, processed AFM topography:** trace and retrace agree poorly (r = 0.29;
  0.55 at the best shift), FIRE topography trace and retrace agree well (r = 0.97).
- **Polymer EDS:** the sponsor's 12 element maps and the C, O, Al windows of the cube carry no
  contrast between the two phases (kappa 0.01 against the FIRE classes).

## Rules

Raw data is never modified and never committed. Derived data goes to `data/derived/` with the
script that produced it. Figures made from the data may be committed under `docs/figures/`
(approved by Quantum Design); the original files may not.

