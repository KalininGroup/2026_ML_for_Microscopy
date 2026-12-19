# What Pigeon does and how the pipeline works

**Question:** where should a microscopist measure next? Pigeon uses fast SEM signals (secondary electrons, the four
backscatter (BSD) quadrants, EDS chemistry) to **find** candidate regions, **explain** their contrast (composition vs.
surface relief) and **recommend** the next measurement (finer AFM, slower EDS, or skip), with the evidence and the
uncertainty behind each recommendation. It never moves the stage; a human makes every decision.

Two pipelines share a common SEM-µm coordinate frame:

```
              ┌────────────────────── AFM pipeline (src/afmflow) ──────────────────────┐
 SE / BSD ──► │ level AFM → noise → register to SEM grid → registration check →       │──► decision_table.csv
 AFM        ─►│ features → BSD-quadrant height model → decision (shape/composition/…) │    REPORT.md, figures
              └───────────────────────────────┬────────────────────────────────────────┘
                                              │ export_afm_to_eds.py  (AFM height → native EDS cells)
              ┌───────────────────────────────▼──── EDS processing (brass) ───────────┐
 EDS cube ──► │ data checks → Kα maps + GMM phases → EDS↔SEM registration →           │──► measurement plan
              │ spatially validated ML → EDS-informed measurement planning            │
              └───────────────────────────────┬────────────────────────────────────────┘
                                              │ run_brass_preview.py
                                              ▼
            request planner → frozen plan (+hash) → reveal / EDS-only report → replay / benchmark
```

## AFM pipeline, step by step

`run_afm.py` calls `pipeline.run_field` once per field defined in `config.FIELDS`. Each field names its channels
by **role**; a missing role switches the matching step off (e.g. the wire survey has no AFM, so it runs in *survey mode*).

| # | Step | Functions | What happens |
|---|---|---|---|
| 1 | Reference grid | `io.load` | The SEM SE image and its JSON sidecar define the common grid (stage µm). |
| 2 | Material channels | `io.load`, `core.stage_transform`, `core.to_grid` | BSD composition, EDS maps or FIRE maps are resampled onto the reference grid. |
| 3 | AFM levelling | `core.auto_crop_rows`, `core.level` | Settling rows at the scan start are cropped; a robust polynomial background (iterative MAD clipping) is removed. |
| 4 | Noise floor | `core.noise_from_pair`, `core.noise_from_rows` | Noise σ from trace–retrace (or a repeat scan); adjacent-row fallback without retrace. All relief is later expressed in σ. |
| 5 | Registration | `core.package_transform`, `core.stage_transform`, `core.match_register` | AFM → SEM grid from the package transform, saved stage coordinates, or template matching over scale and sign. |
| 6 | Features | `core.feature_maps`, `core.detect` | Gradient, local std and entropy maps; regions with robust gradient z above threshold become AFM features. |
| 7 | Registration check | `core.registration_check`, `core.registration_flag`, `core.consensus_offset` | NCC search against SE, BSD and EDS channels, grouped by detector family. Flag: **CONSISTENT / OFFSET / UNVERIFIED / CONFLICT / unchecked**. An offset is reported for review, never applied. |
| 8 | Height comparison | `core.relief_stats`, `core.ecc_refine` | AFM vs. BSD height at a common resolution (r, RMSE, gain); ECC refinement is kept as a diagnostic. |
| 9 | Candidates | `core.candidates`, `core.material_z` | AFM features plus connected components of each material z-map, merged when they overlap. |
| 10 | Decision | `core.measure`, `core.conclude`, `core.decision_table` | Each candidate gets a relief flag (P95–P5 > `relief_z`·σ) and a material flag (\|z\| > threshold), mapped by `core.DECISION` to *shape*, *composition*, *mixed*, *flat or hidden*, *not enough data* … with a next measurement and priority. |
| 11 | Stability | `core.stability` | The decision is recomputed for every registration variant × threshold factor (0.8, 1.0, 1.2); the agreement fraction is stored per candidate. |
| 12 | BSD geometry | `core.bsd_geometry`, `core.integrate_fc` | Four-quadrant BSD differences → slopes → Frankot–Chellappa integration → height, fitted to AFM and scored on spatially held-out halves. |
| 13 | Information map | `core.entropy_tiles` | Per-tile height entropy above the noise entropy: where a finer AFM scan adds most. |
| 14 | Profile and landmarks | `core.feature_profile`, `core.landmarks` | Cross-sections through the top feature; small-patch landmark matching as an extra registration diagnostic. |
| 15 | Exports | `pipeline.run_field` | Levelled AFM, AFM on the reference grid, valid mask and transform, for the EDS bridge. |

### The steps on brass

These figures show each step on the brass field, a Cu–Zn alloy with one large inclusion pit.

::::{tab-set}
:::{tab-item} 1 · Levelling
```{figure} ../Figures/01_level.png
:width: 100%
:alt: Raw AFM height, the robust plane background fitted to it, and the levelled result

Raw AFM height, the robust plane background fitted to it, and the levelled result. The scan-start rows are cropped and the tilt is removed, so the inclusion pit and the polishing scratches show up.
```

:::
:::{tab-item} 2 · Feature maps
```{figure} ../Figures/02_feature_maps.png
:width: 100%
:alt: Height, gradient, local standard deviation and entropy maps computed from the levelled AFM

Height, gradient, local standard deviation and entropy maps computed from the levelled AFM. Features are regions where the gradient z-score is above threshold.
```

:::
:::{tab-item} 3 · Registration
```{figure} ../Figures/03_alignment.png
:width: 100%
:alt: SEM SE reference grid, the AFM placed on that grid, and the BSD shape-from-shading height used as an independent height reference

SEM SE reference grid, the AFM placed on that grid, and the BSD shape-from-shading height used as an independent height reference.
```

:::
:::{tab-item} 4 · AFM vs reference
```{figure} ../Figures/04_afm_minus_reference.png
:width: 100%
:alt: AFM relief, BSD-derived relief and their difference at a common resolution

AFM relief, BSD-derived relief and their difference at a common resolution. Residuals concentrate at the pit edges, where alignment and the BSD height model both matter most.
```

:::
:::{tab-item} 5 · Decision map
```{figure} ../Figures/05_decision_map.png
:width: 90%
:alt: Each candidate is labelled shape, composition, mixed, flat or hidden, not enough data, or outside the SEM/BSD field

Each candidate is labelled shape, composition, mixed, flat or hidden, not enough data, or outside the SEM/BSD field. Numbers are the rank; the yellow line is the AFM field.
```

:::
:::{tab-item} 6 · Information map
```{figure} ../Figures/06_entropy_tiles.png
:width: 100%
:alt: Entropy of each 64-pixel AFM tile above the noise entropy

Entropy of each 64-pixel AFM tile above the noise entropy. The highest-ranked tiles mark where a finer AFM scan would add the most information.
```

:::
:::{tab-item} 7 · BSD geometry
```{figure} ../Figures/07_bsd_geometry.png
:width: 100%
:alt: Height reconstructed from the four BSD quadrants and fitted to AFM; held-out r = 0

Height reconstructed from the four BSD quadrants and fitted to AFM; held-out r = 0.54 / 0.72 on opposite halves. The scatter shows that the pit depth is underestimated.
```

:::
:::{tab-item} 8 · Feature profile
```{figure} ../Figures/08_top_feature_profile.png
:width: 100%
:alt: Across and along profiles through the top feature: a pit about 486 nm deep and 2

Across and along profiles through the top feature: a pit about 486 nm deep and 2.81 µm wide at half depth.
```

:::
:::{tab-item} 9 · Landmarks
```{figure} ../Figures/09_registration_landmarks.png
:width: 100%
:alt: Small-patch landmark residuals (arrows ×5)

Small-patch landmark residuals (arrows ×5). Residuals point consistently in one direction (dx ≈ 1.7–3 µm, dy ≈ −0.8 µm): a systematic offset rather than random scatter, which is why brass registration is flagged and kept provisional.
```

:::
::::

Parameters live in `config.DEFAULTS` and can be overridden per field with `params`.

### Outputs per field

| File | Content |
|---|---|
| `decision_table.csv` | Ranked candidates: position, relief, channel z-scores, conclusion, next measurement, confidence, stability, provenance |
| `features.csv` | AFM features with relief, confidence and SEM-frame position |
| `registration_check.csv`, `registration_comparison.csv`, `registration_provenance.json` | Registration evidence and which channels may corroborate it |
| `registration_landmarks.csv`, `registration_landmark_summary.csv` | Landmark displacements (full mode only) |
| `entropy_tiles.csv` | Information per AFM tile |
| `01_level.png` … `09_registration_landmarks.png` | Figures for each step |
| `exports/` | `afm_levelled_um.npy/.tif`, `afm_on_ref_grid_um.npy`, `afm_valid_mask_on_ref.npy`, `registration.json` |

`run_afm.py` also writes `REPORT.md` and `summary_all_fields.csv` across fields.

## EDS processing (brass)

1. **Data checks:** spectra, maps and scan geometry are validated.
2. **Peak extraction and phases:** background-subtracted Kα maps, Cu ratio, GMM phase segmentation and a low-yield mask.
3. **EDS ↔ SEM registration:** nominal scan rectangles, then a landmark-fitted translation with an acceptance gate.
4. **Correlative ML:** a survey model predicts EDS classes from fast SE/BSD signals, scored with spatial cross-validation (AFM is evidence, not a predictor).
5. **Measurement planning:** EDS-informed and survey-only plans.

`eds_bridge.afm_to_eds_grid` (via `export_afm_to_eds.py`) averages AFM height into native EDS cells by area overlap
and stores a coverage mask; it adds no chemical resolution.

## Measurement planning layer

1. **Request planner** (`request_planner.plan`): a supported request (e.g. *Cu-rich with notable relief*) is turned
   into a fixed number of target and exploration ROIs from survey features only. The plan and its hash are saved first.
2. **Reveal** (`request_planner.reveal_plan`, `report_eds_evidence.py`): measured EDS and AFM evidence is checked
   afterwards, under both registration placements; ROIs without common coverage stay `UNTESTED`.
3. **Replay** (`adaptive_replay.replay`): conditional follow-up under a credit budget (EDS cost 1, AFM cost 2 by default).
4. **Benchmark** (`measurement_benchmark.benchmark`): budget-matched comparison against chemistry-only, BSD and random policies.
5. **Material planner** (`material_planner`): field-specific channel rules for polymer and wire.

### Planning outputs on brass

::::{tab-set}
:::{tab-item} Unified decision map
```{figure} ../Figures/unified_decision_map_preview.png
:width: 100%
:alt: Output of `run_brass_preview

Output of `run_brass_preview.py`: 42 candidate records from the AFM pipeline, with EDS recommendation ROIs (E1–E5) shown on the SEM, EDS total signal and AFM (proposed offset) panels. Grey means no AFM coverage. Registration is provisional.
```

:::
:::{tab-item} Request plan
```{figure} ../Figures/request_plan.png
:width: 100%
:alt: Output of `run_request_planner

Output of `run_request_planner.py` for *Find Cu-rich regions with notable surface relief*: three target hypotheses (cyan) and two diagnostic exploration ROIs (orange), shown on the out-of-fold Cu score, the BSD relief proxy and the outside-training-range mask.
```

:::
:::{tab-item} Benchmark
```{figure} ../Figures/measurement_efficiency_preview.png
:width: 100%
:alt: Output of `run_measurement_benchmark

Output of `run_measurement_benchmark.py`: joint target hits (Cu-higher EDS **and** measured AFM relief) against the number of ROIs, under the saved placement, the offset placement and both. Policies: combined survey score, chemistry only, BSD relief only and random (5–95 % band).
```

:::
::::

## How the challenge tasks map to the code

::::{tab-set}

:::{tab-item} 1 · Explain the contrast
Each candidate is scored on AFM relief (in noise σ), BSD composition z and EDS z, and labelled *shape*,
*composition*, *mixed* or *flat/hidden*. Code: `core.DECISION`, `core.decision_table`.
:::

:::{tab-item} 2 · Surface from BSD
Four-quadrant BSD → height, validated against AFM on spatially held-out halves (brass r = 0.54 / 0.72).
Code: `core.bsd_geometry`.
:::

:::{tab-item} 3 · Recommend measurements
Ranked candidates with `next_measurement`, confidence and supporting channels; frozen request plans; replay and
benchmark. Output: `decision_table.csv`, `results/request`.
:::

:::{tab-item} 4 · Transfer
The same AFM pipeline runs unchanged on brass, polymer (fine and broad), the Nb₃Sn wire AFM field and a 700 µm survey.
:::

:::{tab-item} Uncertainty
Noise-normalised decisions, registration flags by detector family, stability across thresholds and placements,
spatial cross-validation. None of these is an independent metrological validation; see {doc}`PIGEON_EVIDENCE`.
:::
::::
