# Methods

## 1. Measurement physics (what each signal tells us)

### 1.1 Secondary electrons (SE)
- Mostly topographic and edge contrast (escape depth of a few nm; edge and tilt effects).

### 1.2 Backscattered electrons (BSD): composition and topography
- BSE yield rises with mean atomic number Z, which gives composition contrast.
- Four-quadrant detector: the **sum** of the quadrants is mostly composition; **differences** between opposite quadrants are mostly local surface slope (shape from shading).

### 1.3 EDS (energy-dispersive X-ray spectroscopy)
- Characteristic X-ray lines (Cu Kα ≈ 8.05 keV, Zn Kα ≈ 8.64 keV; Nb, Sn, Ta lines for the wire) on top of a bremsstrahlung background.
- Interaction volume is about 1 µm, so EDS is spatially coarser than SE/BSD.
- Values are **recorded signal, not calibrated concentrations**. Low yield can come from topography or absorption (shadowing), not only from chemistry.

### 1.4 AFM topography
- Direct height measurement with nm vertical resolution. Artefacts include tip convolution, scanner bow/tilt, and settling at the start of a scan.
- FIRE / contact-mode channels (polymer) are uncalibrated, so we treat them as exploratory.

### 1.5 Samples
| Sample | Physics of interest | Expected contrast |
|---|---|---|
| Cu–Zn brass (two-phase) | α/β phases differ slightly in Zn; inclusion | Weak Z contrast, inclusion has relief and composition |
| PS/LDPE polymer | Phase-separated domains, mechanical contrast | Weak EDS, AFM/FIRE domains |
| Nb₃Sn wire | Multiscale filament structure; Cu matrix, Nb/Sn, Ta barrier | Strong elemental contrast |

---

## 2. AFM pipeline 

### 2.1 Loading and geometry (`io.py`)
- Arrays plus JSON sidecars give a `Grid(x0, y0, dx, dy, nx, ny)` in stage µm. Pixel *i* sits at `x0 + i·dx` (pixel centre).
- Sample folders are located with `resolve_base()`, so any unzip layout works.

### 2.2 Levelling and noise (`core.level`, `noise_from_pair`, `noise_from_rows`, `auto_crop_rows`)
- Robust plane fit: order `level_order=1`, iterative clipping at `level_clip=2.5` MAD, 5 iterations.
- Scan-start settling rows are cropped automatically (`crop_top_px="auto"`, at most 15 % of rows).
- **Noise:**
  - trace − retrace difference, when a retrace exists
  - a repeat scan (wire)
  - otherwise the adjacent-row difference
- Measured noise: brass 5.2 nm, polymer_fine 4.0 nm, polymer_broad 2.8 nm, wire 1.5 nm.

### 2.3 Feature maps and detection (`feature_maps`, `detect`)
- Maps:
  - height
  - gradient magnitude
  - local standard deviation (window `std_win_px=15`)
  - local entropy (scikit-image, `ent_radius_px=7`)
- Detection threshold: robust z > `thresh_z=2.5`, minimum region `min_region_um2=0.35` µm².

### 2.4 Registration AFM → SEM grid (`package_transform`, `stage_transform`, `match_register`, `to_grid`)
| Method | Used for | Principle |
|---|---|---|
| `package_json` | brass | Dataset's feature-anchored transform (one landmark: the inclusion) |
| `stage` | polymer | Saved stage coordinates |
| `match` | wire_afm | Template matching (high-pass NCC over scale and sign) against the EDS Nb map; corrects the AFM scan size (~20 µm, not the labelled 60 µm) |
- Optional OpenCV ECC translation refinement on gradient images (`ecc_refine`).

### 2.5 Independent registration check (`registration_check`, `consensus_offset`, `registration_flag`)
- AFM (on the SEM grid) is cross-correlated with each SEM-side channel (SE, BSD height/composition, EDS):
  - search radius 5 µm, high-pass 3 µm, compared at 0.1 µm pixels
- **Flags:**
  - **verified:** a channel matches clearly (prominence ≥ 6) within 1 µm of the saved position
  - **OFFSET:** a clear match, but at a shifted position
  - **UNVERIFIED:** no clear match
- The consensus offset is the median shift of the channels that match clearly (prominence ≥ 5). It is applied only if `apply_found_offset=True`.
- Results: brass OFFSET 1.6 µm (reported only), polymer_fine OFFSET 4.8 µm (applied), polymer_broad UNVERIFIED, wire OFFSET 1.5 µm.

### 2.6 AFM vs height reference (`relief_stats`)
- Comparison at `compare_res_um=0.15` µm: Pearson r, RMSE and gain against the BSD shape-from-shading height (or a coarser AFM scan).
- Brass: r 0.50, RMSE 42 nm. Polymer_fine: r 0.51, RMSE 11 nm. Polymer_broad: r 0.63, RMSE 116 nm.

### 2.7 Task 2: BSD-quadrant height (`bsd_geometry`, `integrate_fc`)
- Quadrant differences give slopes. These are integrated to height with Frankot–Chellappa (Fourier) integration (`integrate_fc`), high-pass filtered at `hp_um=3.0`, and gain-fitted against AFM using spatial folds.
- Held-out r: brass 0.54 / 0.72, polymer_fine 0.50 / 0.15, polymer_broad −0.04 / −0.11.

### 2.8 Task 1: candidates and decision (`candidates`, `measure`, `conclude`, `decision_table`, `DECISION`)
- Candidates come from AFM features plus material-channel components (`min_comp_um2=0.12`, merged within `merge_um=1.0`, at most 25 per channel).
- Per candidate:
  - **relief flag:** p95 − p5 relief > `relief_z=6` × noise
  - **material flag:** |z| of the material channels (BSD composition, EDS Zn fraction, …) above threshold
- Decision matrix (relief, material) → label and next measurement:

| relief \ material | 1 | 0 | no SEM/BSD data |
|---|---|---|---|
| **1** | mixed → finer AFM + slower EDS (priority 1) | shape → finer AFM (3) | outside SEM/BSD field (4) |
| **0** | composition → slower EDS (2) | flat or hidden → check AFM phase (4) | outside SEM/BSD field (4) |
| **no AFM** | not enough data → AFM scan there (2) | outside AFM, no contrast → skip (5) | |

### 2.9 Stability and information content (`stability`, `entropy_tiles`)
- Stability: the decision is recomputed with thresholds × `factors=(0.8, 1.0, 1.2)` and with each alternative registration. A candidate counts as stable if its label never changes.
- Entropy tiles (`tile_px=64`): excess information over the noise floor, in bits per tile, which points to where a finer scan adds most.

### 2.10 Landmark validation and profiles (`landmarks`, `feature_profile`)
- `lm_n=12` patches (1 µm), each searched within ±3 µm and accepted at NCC ≥ 0.4, give residuals that estimate registration uncertainty (polymer_fine ±2.8 µm).
- Profile of the top feature: amplitude and width (brass pit −486 nm, 2.8 µm).

---

## 3. EDS pipeline 

### 3.1 Data checks

### 3.2 Peak extraction and phase segmentation
- Background-subtracted Kα maps: peak window minus neighbouring background windows. These are compared with the supplied maps (Pearson/Spearman).
- Cu ratio = Cu / (Cu + Zn); low-yield mask on total counts.
- Gaussian mixture model (GMM) on the ratio gives phase membership and its uncertainty. A sensitivity test varies the integration windows.

### 3.3 EDS ↔ SEM registration
- Nominal scan rectangles, a resampling audit, and aggregation of SEM/BSD onto the native EDS cells.
- Translation fitted to landmarks; acceptance gate RMS ≤ 1 and max ≤ 2 EDS pixels on held-out landmarks.

### 3.4 Correlative ML with spatial validation
- EDS-only anomaly and uncertainty analysis, then a survey model that predicts EDS classes from fast signals only (SE/BSD).
- Spatially separated folds: `BLOCK` and `BUFFER` pixels between them. Metrics: accuracy, balanced accuracy, AUC, Brier score.
- Optional AFM evidence via `afm_on_eds_grid.npz` (see §4).

### 3.5 Measurement planning
- EDS-informed recommendations: low-yield components and GMM ambiguity, ranked.
- Survey-only replay: recommendations using fast signals only, then checked against the EDS. This is retrospective, not a claim about acquisition efficiency.

---

## 4. AFM ↔ EDS integration 
- Common frame: SEM-grid µm.
- For each native EDS cell, the bridge computes cell edges from the cell centres (`x/y_stage_sem_frame` from the EDS registration) and averages the valid AFM pixels inside each cell (summed-area tables). A cell is valid at coverage ≥ 0.8.
- Output format: `height`, `valid` and the EDS registration coordinate arrays, copied verbatim, plus a json with `height_unit` and `alignment_evidence`.
- Optional application of the registration-check offset, and a sanity check on the distance from the top feature to an EDS cell.

---

## 5. Validation summary and uncertainty
| Quantity | Value | Method |
|---|---|---|
| AFM noise | 1.5–5.2 nm | trace/retrace or repeat scan |
| Registration uncertainty | ~1.5–4.8 µm offsets; ±2.8 µm landmark scatter (polymer_fine) | independent check, landmarks |
| BSD-height held-out r | 0.54 / 0.72 (brass) | spatial folds |

## 6. Assumptions and known limitations
- Registration is provisional and not metrology-certified. Brass relies on a single landmark (the inclusion).
- EDS is recorded signal (no ZAF/quantification), and its spatial resolution is limited by the interaction volume.
- BSD quadrants and FIRE are experimental/uncalibrated.
- Wire: the AFM scan size was inferred by matching; SE↔EDS alignment is unverified.
- Thresholds were set on brass and need retuning for the 700 µm wire survey.

## 7. References