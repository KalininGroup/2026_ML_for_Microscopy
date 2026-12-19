# `frametoforce`: quality-controlled loader for the Challenge 2.2 coordinates

Loads `3DStack13-1-coord.npy` safely, applies the team's quality-control rules (Elena Polyakova,
*Quality control first*, Report 2, 15 Dec 2026), classifies every heavy-atom sighting by site,
and exports pandas tables for ML and for comparison with DFT/MLIP models.

Bright atoms are **heavy atoms (identity unverified)**. Site labels such as `SiC3` describe geometry
(three carbon neighbours), not a verified element. Frames are numbered 1–50. Scale: 0.157 Å/px.

## Run

```bash
pip install numpy scipy pandas matplotlib
cd src
python -m frametoforce.run_qc ../data/3DStack13-1-coord.npy --out ../qc_out
```

Runs in about 5 s. In Python:

```python
from frametoforce.loader import build_tables, QCParams
atoms, heavy, bonds, frames = build_tables('data/3DStack13-1-coord.npy', QCParams())
clean_CC = bonds[bonds.use_geometry]                     # C–C bonds that pass QC, frames 1–32
sic3 = heavy[(heavy.site == 'SiC3') & (heavy.zone != 'excluded')]
```

## What it does

| Step | Rule | Code |
|---|---|---|
| Safe load | `coord.npy` is a pickle; a restricted unpickler only allows numpy array reconstruction (no `allow_pickle=True`) | `load_coords` |
| Bonds | C–C ≤ 1.80 Å, heavy–C ≤ 2.15 Å, heavy–heavy ≤ 2.60 Å (projected) | `_bonds` |
| Crystal check | a C atom passes if it sits in three closed 6-rings and all its first and second neighbours do too | `analyse_frame` |
| Frame limits | frames 1–6 `whole`, 7–32 `patch` (only atoms that pass), 33–50 `excluded` | `frame_zone` |
| Sites | `cluster` (≥3 linked heavy atoms), `pair`, else by carbon neighbours: `SiC3` (3), `SiC4` (4), `edge` (≤2), `other` (≥5) | `classify_site` |
| Overlaps | a C closer than 1.30 Å to a heavy atom is a duplicate or overlapping detection: `overlap = True` (252 of 970 sightings) | `build_tables` |
| Strict sites | `site_strict = 'SiC3'` only if no overlap and all 3 C at 1.35–1.95 Å; `'SiC4'` if all 4 C at 1.65–2.10 Å; otherwise `'SiC3?'` / `'SiC4?'` | `strict_site` |
| Tracking | frame-to-frame mutual nearest neighbour within 0.75 Å | `_track` |
| Anchors | same track, same number of C neighbours, ≤0.6 Å move between frames, ≥3 consecutive frames; `anchor_confirmed` from the 3rd frame on | `_anchors` |

All thresholds are fields of `QCParams`.

## Outputs

| File | Content |
|---|---|
| `atoms.csv.gz` | frame, idx, row/col (px), x/y (Å), class, n_C, n_heavy, n_rings6, crystal_pass, zone, use_lattice |
| `heavy.csv` | per sighting: site, n_C, cluster_size, dHC_mean_A, dHC_A (all C distances), track, anchor_id, is_anchor, anchor_confirmed, use_geometry |
| `bonds.csv.gz` | frame, i, j, type, d_A, both_pass, use_geometry |
| `frames.csv` | per-frame counts and crystal fraction |
| `summary.json` | headline numbers below |
| `qc_map_frames.png` | crystal check for frames 1, 6, 25, 50 (green = pass, red = fail, yellow = heavy atom) |

## Results (15 Dec 2026) and cross-check with Report 2

| Quantity | This loader | Elena, Report 2/3 |
|---|---|---|
| C atoms that pass, frames 1 / 6 / 25 / 50 | 791 / 606 / 206 / 46 | 761 / 566 / 194 / 38 |
| C–C bond, QC bonds (frames 1–32) | 1.422 Å, spread 0.069 Å (n = 16 530) | spread 0.069 Å |
| Heavy-atom sightings | 970 | 970 |
| Tracks / single-frame | 581 / 398 | 569 / 385 |
| Heavy atoms in fully intact crystal | 0 | 4 |
| Anchors (sightings) | **28 (88)** | **36 (134)** |
| Anchors with 3 C, mean projected distance | 14, 1.63 Å | 21, 1.63 Å |
| Anchors with 2 C | 8, 1.68 Å | 15, 1.69 Å |
| SiC3 sightings, frames 1–32, all | median 1.575 Å, mean 1.589 ± 0.008 Å (n = 188) | |
| **SiC3 strict, frames 1–32** | **median 1.593 Å, mean 1.603 ± 0.009 Å (n = 103)** | 1.594 ± 0.007 Å (261 sites); 1.61 Å strict |
| **SiC4 strict, frames 1–32** | **median 1.864 Å (n = 4)** | 1.85 ± 0.05 Å (8 sightings) |

**SiC3 vs MACE-MP-0:** the projected Si–C for a buckled Si in a 5×5 cell is 1.581 Å; strict SiC3 sites give
1.593 Å (median, n = 103). A planar Si would give 1.674 Å and the 3-D bond is 1.805 Å, so the image is
consistent with a buckled substitutional site. The QE check of the buckling height is pending.

### Known differences to resolve with Elena

- **Anchors: 28 here, 36 in her code.** Distances agree; the count does not. Her definitions of "same place",
  "bonded neighbours" and the treatment of missed frames may differ. Her `anchors.py` would settle it.
- Crystal-pass counts are 4–20% higher here (different bond or ring rules at hole edges).
- The **89% / 58% / 39%** in her report use a denominator of "carbon away from holes and contamination" from an image
  mask; this loader only reports pass counts and the fraction over all listed C.
- Plain `SiC4` (median 1.63 Å) is contaminated by overlapping detections; use `site_strict == 'SiC4'` (1.864 Å,
  n = 4, against her 1.85 Å). The strict windows select by distance, so they can bias the median toward the
  window centre: quote both numbers.
- 252 of 970 sightings have a C within 1.30 Å of the heavy atom. Worth checking with Elena whether these are
  double detections in the organizers' list.
