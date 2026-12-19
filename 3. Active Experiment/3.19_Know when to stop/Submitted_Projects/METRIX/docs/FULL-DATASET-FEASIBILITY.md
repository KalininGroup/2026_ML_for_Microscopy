# METRIX — Full Dataset (HCCI Extended Track) Feasibility Assessment

- Project: **METRIX — Reliability-Aware Microstructure Analysis** (3.19 Know When to Stop, dFRYX LAB)
- Date: 2026-12-16 (Thai time)
- Status: **assessment only — Extended Track NOT adopted; METRIX v1 uses the frozen Standard Starter dataset**
- **Alignment verdict: UNCONFIRMED.** Extra-condition content registration beyond sampled frame/mask dimensions is not verified (VEGA3 native-scale content mismatch; HNL 5/10/20 kV content probe inconclusive). No further audit/decoder work is planned before the deadline; the Extended Dataset is not used for any v1 result.
- Evidence sources: read-only HTTP Range inspection of Zenodo archive `HCCI Dataset .zip` (central directory, metadata workbook, targeted PNG/mask reads in memory), `data/selection.csv`, `data/processed/index.json`, and the Structure Metadata Audit completed by DeepSeek 1017. Nothing from the Full Dataset was extracted to disk or used for training/tuning.
- Authorization conditions from Bashir Kazimi (Slack): additional images may be used for training only if (1) all views of the held-out specimen are excluded from training and tuning, (2) the standard starter evaluation stays unchanged, (3) all additional images used are listed, and (4) a starter-training-subset-only comparison is included.

## 1. Structure, size and download feasibility

| Quantity | Verified value |
|---|---|
| Zenodo record / DOI | `10.5281/zenodo.21931379` (v1, published 2026-08-14), CC BY 4.0 |
| Archive | `HCCI Dataset .zip` (note the stray space), 4,300,445,667 B (~4.00 GiB / 4.30 GB) |
| ZIP entries | 1,570: 2 dirs + 1,568 files; 774 real `Images/NNN.png` + 774 real `Masks/NNN_Mask.png`; 6 image + 2 mask AppleDouble `._*` junk (4,096 B each) + 10 `__MACOSX` sidecars; root `Classes.txt` (420 B) and `Metadata_All_Samples.xlsx` (64,373 B) |
| Real image payload | 774 PNGs, 4,211,221,382 B uncompressed (~3.92 GiB), median 5.2 MiB, range 2.32-8.09 MiB; whole archive compressed = 4.00 GiB |
| Masks | 774 PNGs, 89,668,544 B uncompressed (~84 MiB compressed); only **12 distinct masks** (one per ROI) repeated 60-66 times |
| Measured download throughput | ~0.28 MB/s (4 MB HTTP Range read took 14.33 s) |
| Implied full-archive download | ~4.3 hours + extraction + disk (~4.2 GiB images) -> **not feasible on the Critical Path** |
| Bounded pilot | Helios NanoLab 5 kV + 20 kV, SE/BSE low/high, all 12 ROIs = 24 quads = **96 images**, 490.6 MB (467.9 MiB) images + 11.1 MB uncompressed masks (12 distinct masks) -> **~30-40 min at measured throughput**, plus preprocessing |

**Transfer ledger (honest disclosure):**
- Main session: central-directory reads (~1-2 MB), metadata workbook 64 KB, 6 sampled masks (~0.7 MB), 5 sampled extra images (~25.4 MB), and the Structure Metadata Audit's own measured items (~23 MB).
- **Breach by the Structure Metadata Audit subagent (DeepSeek 1017):** an aborted scale-sweep probe re-downloaded a 4.4 MB member repeatedly (~51x) before it was killed; estimated **300-450 MiB** transferred. Nothing was written/extracted, and measured facts came from central directory/workbook, but the subagent's 80 MiB cap was breached. This is recorded so the team does not repeat unbounded remote reads.
- No full archive was downloaded. All remaining checks must avoid repeated member loads.

## 2. Specimen IDs and metadata

- Metadata workbook: 777 data rows x 15 columns, zero blanks, unique File Name 1-830 with gaps, no duplicate IDs.
- **Valid triples (image + mask + metadata): 774.** Metadata-only orphan IDs **10, 20, 30** (all AsCast; G4 5 kV BSE low, G4 10 kV SE low, G4 20 kV InLens low) have no PNG/mask.
- **Exactly 3 specimens** (no 4th specimen): `AsCast` 260 valid, `Q980_0h_WC` 258, `Q980_9h_AC` 256; each has 4 ROIs = 12 ROIs (Overview/Detail x Nital/Vilella).
- Valid images per ROI: 60-66. Starter 48 are a strict subset: all **Helios NanoLab 10 kV SE/BSE low/high**, Overview 600x / Detail 3250x, low dwell 0.3 or 0.5 us, high dwell 10 us. **No other Helios NanoLab 10 kV SE/BSE low/high images exist** in the archive.
- Additional valid data: **726 images** (AsCast 244, Q980_0h_WC 242, Q980_9h_AC 240).
- Acquisition grid across all valid images: 4 SEMs — Helios G4 PFIB CXe 212, Helios NanoLab 215 (48 starter + 167 extra), Zeiss Gemini 212, VEGA3 XMH 135; 3 voltages — 5 kV 260, 10 kV 262 (incl. 3 orphans) / 259 valid, 20 kV 255; detectors SE 284/BSE 278/InLens 213/ABS 2 across all metadata (valid: SE 259+BSE 253 extra plus starter 48; InLens 212, ABS 2 all extra); 8 magnifications; 2 etchings (valid: Nital 390, Vilella 384; metadata Nital 390, Vilella 387 because the 3 orphans are Vilella).
- Dwell is instrument-specific, not constant: G4 low 5e-7 s / high 1e-5 s; HNL low 3e-7 or 5e-7 / high 1e-5; Zeiss low 1.66667e-6 / high 1.29329e-5; VEGA low 3.2e-7 / high 1e-5. Metadata outliers: IDs 517 (G4 InLens high 5e-6), 725 (Zeiss BSE high 2.573e-5), 727 (Zeiss InLens high 9.70e-6), one Zeiss low 1.25e-6 — quarantine these if ever used.
- No repeated acquisitions per condition: max 1 image per (ROI, SEM, voltage, detector, dwell category). **No new annotated regions** and no within-condition repeats.

## 3. Label compatibility

- `Classes.txt` defines 7 phase classes; target **`EutecticCarbides_all` = magenta RGB (255,0,255)**. Other palette entries: green (0,255,0), orange (247,148,29), yellow (255,255,0), blue/cyan/brown for other phases.
- Masks are RGB PNGs at the ROI's full reference frame, not the starter 1024x1024 crop. Sample ROI `Q980_0h_WC_Detail_Nital`: full frame **2476x1762**, colors `[0,255,0], [247,148,29], [255,0,255], [255,255,0]` (4 present classes), magenta fraction **0.3242545**. The starter crop `crop_yxhw = [369, 726, 1024, 1024]` has magenta fraction **0.4169044**, pixel-identical to `data/processed/labels/Q980_0h_WC_Detail_Nital.npy` (**0 mismatching pixels out of 1,048,576**). Thus the starter labels are the central 1024x1024 crop of the same full-frame mask.
- Every image ID has a corresponding mask ID; all 774 masks are RGB and grouped into **12 unique byte-identical per-ROI mask files**; no orphan masks or images.
- Frame size is common **within an ROI across instruments** (e.g. AsCast_Overview_Nital 2889x1974; Q980_0h_WC_Detail_Nital 2476x1762), but varies across ROIs; each ROI has its own `crop_yxhw` if the starter 1024x1024 crop convention is reused. Extra images sampled across all four SEMs (IDs 658 HNL 5 kV SE low, 682 HNL 20 kV SE low, 492 G4 10 kV BSE low, 780 Zeiss 10 kV BSE low, 582 VEGA 10 kV BSE low) are **RGBA 2476x1762**, matching the mask dimensions exactly. Pixel-level alignment across all conditions is not exhaustively verified (see Residuals).

## 4. Registered SE/BSE, low/high dwell availability

- All 12 ROIs have SE, BSE, InLens, low and high dwell available in the archive; **SE/BSE valid cells = 560** (SE low 142, SE high 141, BSE low 136, BSE high 141); starter occupies 12 of each cell (48). **Extra SE/BSE cells = 512** (SE low 130, SE high 129, BSE low 124, BSE high 129).
- **Complete SE/BSE low/high quads = 133 total**: 12 starter quads + **121 all-extra quads** + 0 mixed. 10 partial groups (missing one of four cells) explain the remainder of the 512 extra cells (484 in complete quads + 28 partial cells).
- Extra complete quads by SEM/voltage:
  - Helios G4 PFIB CXe: 5 kV 10, 10 kV 11, 20 kV 11 (total 32)
  - Helios NanoLab: 5 kV 12, 20 kV 12 (total 24; no extra 10 kV SE/BSE quad)
  - VEGA3 XMH: 5 kV 10, 10 kV 11, 20 kV 10 (total 31)
  - Zeiss Gemini: 5 kV 11, 10 kV 11, 20 kV 12 (total 34)
- Every ROI has **8-11 complete extra SE/BSE quads** (per ROI: AsCast Detail Nital 10, Detail Vilella 9, Overview Nital 11, Overview Vilella 10; Q980_0h_WC 11, 8, 11, 11; Q980_9h_AC 9, 10, 10, 11).
- ABS exists only as 2 images in AsCast_Detail_Nital and is undocumented on the dataset page; InLens (212 extra images) is not part of the SE/BSE low/high quad design. Full 4-view SE/BSE quads are the clean extension unit.

## 5. Leakage, duplicates and overlap (Zenodo Labels Leakage Audit — executed inline, read-only)

This audit was executed directly with inline Python after the delegated GLM subagent failed (see Execution Log). Findings:
- **Exact image duplicates: 0** among all 774 images by ZIP CRC32 + uncompressed size; **0** image duplicate groups mixing starter and extra IDs. (No image is a byte-duplicate of a starter image.)
- **Masks: 12 identical-mask groups**, one per ROI; each group contains 60-66 copies (the ROI's every image ID). **0 mask groups span more than one ROI or specimen.** Pixel check on `Q980_0h_WC_Detail_Nital` confirmed 6 sampled mask files (starter 669-672 and extra 658/682/492/780/582) are **byte- and pixel-identical** (SHA-256 prefix `0387484084f4`, RGB 2476x1762, magenta fraction 0.3242545). Therefore every acquisition of a given ROI shares the same reference label map, as the Zenodo description also states (12 manually annotated masks propagated across 777 images, registered with SIFT + manual correction in Fiji).
- Consequence: **random image-level splitting would leak labels** (same ROI/mask in train and test). Our protocol splits by **specimen** (all views/conditions/ROIs of a specimen held out together), so additional images of training specimens share labels only with their own ROI's training images and never with the held-out specimen. Any Extended Track run MUST keep specimen-level grouping for every image, mask, ROI and condition.
- Metadata IDs 10, 20, 30 are orphans with no files; they cannot leak labels or images.
- No overlap between specimens at the ROI or mask level (all 12 ROI keys map uniquely to one specimen; 0 cross-ROI mask duplicates).

## 6. Eligible additional training images per fold

Eligibility = extra valid images from the two training specimens only for outer folds, or the one training specimen for an inner fold; held-out specimen contributes zero images/masks/views to training or tuning.

| Fold context | Held-out / validation specimen | Eligible extra valid images | Eligible extra SE/BSE images | Eligible complete extra SE/BSE quads |
|---|---|---:|---:|---:|
| Outer fold | AsCast | 482 | 341 | 81 |
| Outer fold | Q980_0h_WC | 484 | 342 | 80 |
| Outer fold | Q980_9h_AC | 486 | 341 | 81 |
| Inner fold | train on AsCast only | 244 | 171 | 40 |
| Inner fold | train on Q980_0h_WC only | 242 | 170 | 41 |
| Inner fold | train on Q980_9h_AC only | 240 | 171 | 40 |

Bounded pilot (Helios NanoLab 5 kV + 20 kV complete SE/BSE quads): 96 images = 24 quads (4 ROIs x 3 specimens x 2 voltages). Per outer fold, after excluding the held-out specimen: **64 pilot images (16 quads)**; per inner single-specimen training fold: **32 pilot images (8 quads)**. All 96 IDs must be listed in a manifest if used; none is used in the current v1.

## 7. Expected benefits for estimator / calibration / reliability / policy

- **Estimator:** More labelled pixels/conditions exist for the **training specimens only**. They may improve per-view polarity/threshold stability and robustness across instruments/voltages, but cannot add independent ROI-level validation (still 12 ROIs, same 12 masks) and cannot reduce the fundamental n=3 specimen limitation. Benefits are plausible, not guaranteed; stronger distribution shift may even hurt simple Otsu rules.
- **Calibration:** Useful for learning detector/condition-specific offsets or linear calibration (e.g. SE bias differs by instrument/voltage/dwell), especially with complete SE/BSE quads. Must be fit inside each outer training fold only. Starter-only comparison is mandatory.
- **Reliability / stopping policy:** More conditions per training ROI could improve the training of reliability cues (mask disagreement, stability, noise/contrast) and make a disagreement gate less noisy than with 8 training ROIs. However the held-out specimen still has only 4 ROIs x 4 starter views, so outer evaluation remains 12 ROIs; extra data is training-only and cannot enlarge the outer test or fix systematic specimen bias.
- **Cost interpretation:** Dwell costs differ across instruments/voltages (see §2); any extended cost proxy must use actual metadata dwell per requested view, not the starter's dwell values. The Standard Starter Evaluation cost protocol stays unchanged.
- **Scientific risk:** Extended data shifts the claim from "fixed 10 kV HNL SE/BSE" to cross-condition robustness; without new ROIs, cross-condition generalization and between-specimen generalization must be reported separately. Registration of VEGA3 to the common frame is questionable at native scale (see §9); exclude VEGA3 until resolved.

## 8. Added implementation time, compute and validation cost

Assuming the bounded pilot (recommended if any extension is attempted):
- Download 490.6 MB images + ~1.4 MB unique masks at ~0.28 MB/s: **~30-40 min** (plus retries; full archive ~4.3 h is not acceptable before the deadline).
- In-memory decode/crop/resize to 1024x1024 starter crops for 96 images: minutes on CPU; storage copy optional but must be separated under `data/extended/` with manifest and exclusion rules.
- Code changes: loader/manifest with specimen grouping, extended training path and starter-only vs extended comparison: **~1.5-2 h**; nested inner + single outer re-run: **~1-2 h**; documentation/plots: ~1 h.
- Total realistic **3-4.5 h** of remaining work plus re-review, with moderate deadline risk. Full 4.2 GiB archive: hours of download plus disk and preprocessing, and still no new ROIs -> **not justified**.
- **Decision rule:** Any extended run is supplementary; it must NOT replace the frozen v1 primary result, must report Starter-only vs Extended under the identical evaluation protocol, must list every extra ID used, and must keep all views of the held-out specimen excluded. If started, do it only after v1 artifacts (results, report, repo) are frozen/pushed.

## 9. Residuals, blockers and recommendation

**Residual unresolved items (not required for Standard Track):**
1. Full pixel-level registration across every extra condition/instrument is not exhaustively verified. Sample checks confirm exact frame dimensions per ROI and identical masks; a 60-image IHDR probe by the Structure Audit found one image per (ROI, instrument) matching the mask dimensions in all 12 ROIs. Prior low-res correlation on AsCast_Overview_Nital suggested VEGA3 BSE-high is poorly aligned with the other instruments (0.45-0.47 vs ~0.92-0.97 among HNL/G4/Zeiss), unresolved; VEGA3 should be excluded from any pilot. A narrow follow-up check (DeepSeek 1017, 25 MB / 8 min cap) completed **PARTIAL** (hit the 25 MB cap; see `docs/AGENT-EXECUTION-LOG.md`): native-scale full-frame correlation for VEGA3 ID 545 vs NanoLab ID 617 was 0.467 (same-geometry control 0.92-0.97); whether a ~1.5× rescale restores alignment was **not resolved** because the scale grid cropped instead of stretching and the cap was exhausted. For the pilot HNL 5/10/20 kV question, frame dimensions were identical across 5/10/20 kV and matched the mask canvas in all 3 ROIs tested (AsCast_Detail_Nital 2515×1920 ids 634/622/646; Q980_0h_WC_Detail_Nital 2476×1762 ids 670/658/682; Q980_9h_AC_Detail_Nital 1959×1792 ids 706/694/718), but content correlation was **inconclusive** — only the top 18-22 rows (~1% of frame, border/databar-dominated) were probed; mid-frame bands would need ~1.5-2 MB per image beyond the remaining budget. No further transfer was spent; this does not block METRIX v1 Standard Track.
2. Dataset documentation says metadata is CSV but only XLSX exists; description omits the 2 ABS images; these are metadata quirks, not blockers for the pilot.
3. No ground truth for additional unannotated ROIs exists (all 774 images cover the same 12 ROIs), so any claim of new-region generalization is impossible from this archive.

**Recommendation to user:** **NO-GO for the Full Dataset / do NOT adopt Extended Track for METRIX v1.** Keep the Standard Starter Evaluation frozen and submit METRIX v1. Optionally, only if the user explicitly approves after v1 is complete, run the bounded 96-image Helios NanoLab 5/20 kV pilot as a clearly-labelled supplementary robustness appendix with starter-only comparison; expected gain is modest relative to 3-4.5 h cost and deadline risk. The full 4.3 GB archive is not feasible and should not be downloaded. Any decision to proceed requires user approval (assistant will not start extended downloads or training unaided).

**What would change the recommendation:** extra time before deadline (not present), confirmed VEGA3 alignment and new independent ROI masks (not present in archive), or a demonstrated failure of v1 that cross-voltage calibration could plausibly fix (v1 already beats starter fixed controls on the frozen starter test; see `docs/METRIX-v1-results.md`).
