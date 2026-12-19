# P2 step 2: mask check (other microscopes vs Helios NanoLab)

Written 2026-12-14T20:11:22-0500 by scripts/other_sem_eval.py, before any prediction or score of the other-microscope images. Per-image numbers: mask_check.csv. Overlay: mask_check_overlay.png.

Images checked: 189 (of 190 in manifest.csv; not in the archive: 20).

| SEM | Detector | Images | Own mask file | Same frame shape as NanoLab | Mask pixel-identical to NanoLab mask | Max seven-class fraction difference (pp) |
|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | BSE | 24 | 24 | 24/24 | 24/24 | 0.000 |
| Helios G4 PFIB CXe | InLens | 24 | 24 | 24/24 | 24/24 | 0.000 |
| Helios G4 PFIB CXe | SE | 23 | 23 | 23/23 | 23/23 | 0.000 |
| VEGA3 XMH | BSE | 23 | 23 | 23/23 | 23/23 | 0.000 |
| VEGA3 XMH | SE | 24 | 24 | 24/24 | 24/24 | 0.000 |
| Zeiss Gemini | BSE | 24 | 24 | 24/24 | 24/24 | 0.000 |
| Zeiss Gemini | InLens | 24 | 24 | 24/24 | 24/24 | 0.000 |
| Zeiss Gemini | SE | 23 | 23 | 23/23 | 23/23 | 0.000 |

## Findings

- Every fetched image has its own mask file in the archive (189/189).
- 189/189 masks have the frame shape of the region's NanoLab mask, and 189/189 are pixel-identical to it (so the seven-class fractions are identical too). Image and own mask always share the frame shape: 189/189.
- So the per-image masks are not separate annotations: they are copies of the one annotation of each region (WEKA plus expert correction, data/README.md; which microscope's images it was drawn on is not stated), and all microscopes' images of a region were registered (resampled) by the dataset authors into one common frame, the frame of the NanoLab images used so far. The metadata pixel sizes are those of the native acquisitions (pixel_size_other / pixel_size_nanolab 0.647-0.877); the registered frame's calibration is not given (data/README.md), so it cannot be checked whether it keeps the NanoLab pixel size exactly.
- Registration quality, measured on images only where possible (edge cross-correlation on the central 768 px of the 1024 crop, the method of scripts/label_alignment.py; descriptive, never used to choose anything; a peak beyond 48 px or below 0.05 counts as no clear peak):
  - offset of each image to the region's NanoLab bse_high image: clear peak for 187/189; among those median 3.2 px, 90th percentile 9.5 px, max 31.0 px; more than 10 px: 18.
  - offset of each image to the region's label: clear peak for 167/189; median 3.6 px, 90th percentile 14.5 px, max 39.6 px. For comparison the NanoLab bse_high images of the same regions: median 5.0 px, max 21.0 px (E1 notes up to about 20 px).
  - Helios G4 PFIB CXe: image-to-NanoLab-image median 2.0 px, max 11.7 px, no clear peak 0/71; image-to-label median 3.8 px, no clear peak 5/71.
  - VEGA3 XMH: image-to-NanoLab-image median 5.0 px, max 31.0 px, no clear peak 2/47; image-to-label median 6.3 px, no clear peak 10/47.
  - Zeiss Gemini: image-to-NanoLab-image median 3.2 px, max 11.4 px, no clear peak 0/71; image-to-label median 2.9 px, no clear peak 7/71.
  Images more than 10 px from the NanoLab image (18): 555 vega3_xmh SE high AsCast_Detail_Nital (-10,-8, peak 0.36); 556 vega3_xmh SE low AsCast_Detail_Nital (+0,-22, peak 0.11); 139 vega3_xmh SE high AsCast_Detail_Vilella (+1,+17, peak 0.26); 140 vega3_xmh SE low AsCast_Detail_Vilella (+12,+2, peak 0.18); 581 vega3_xmh BSE high Q980_0h_WC_Detail_Nital (-12,+19, peak 0.18); 579 vega3_xmh SE high Q980_0h_WC_Detail_Nital (+3,-17, peak 0.25); 580 vega3_xmh SE low Q980_0h_WC_Detail_Nital (+3,-20, peak 0.13); 485 helios_g4_pfib BSE high Q980_0h_WC_Overview_Nital (+10,-3, peak 0.65); 577 vega3_xmh BSE high Q980_0h_WC_Overview_Nital (+11,+5, peak 0.49); 527 helios_g4_pfib BSE high Q980_9h_AC_Detail_Nital (+10,-4, peak 0.57); 528 helios_g4_pfib BSE low Q980_9h_AC_Detail_Nital (+11,-4, peak 0.47); 605 vega3_xmh BSE high Q980_9h_AC_Detail_Nital (+17,+10, peak 0.26); 603 vega3_xmh SE high Q980_9h_AC_Detail_Nital (+4,-14, peak 0.11); 604 vega3_xmh SE low Q980_9h_AC_Detail_Nital (+10,+15, peak 0.08); 815 zeiss_gemini BSE high Q980_9h_AC_Detail_Nital (+10,-4, peak 0.56); 816 zeiss_gemini BSE low Q980_9h_AC_Detail_Nital (+11,-3, peak 0.44); 189 vega3_xmh BSE high Q980_9h_AC_Detail_Vilella (-5,+20, peak 0.14); 190 vega3_xmh BSE low Q980_9h_AC_Detail_Vilella (-1,+31, peak 0.09). Offsets of this size lower IoU; a crop's area fraction moves much less (only through what enters or leaves the crop edge).
- Fill from a registration warp: 0/189 frames have fully zero rows or columns at the frame edge (max 0 lines). Zero-valued pixels inside the image (black clipping, scattered through the frame rather than a border): share in the frame median 0.00%, max 4.89%; in the central 1024 crop median 0.000%, max 6.37%.

## Decision

All checked frames are already in the NanoLab registered frame (same shape, identical mask), so no image is resized (`resized = False` for all; the manifest's planned resize 'none' stands). The pixel size per image is recorded but not applied. Each image is scored against its own mask file, which here equals the NanoLab mask of the region, on the same central 1024 x 1024 crop as the NanoLab evaluation (index.json crop_yxhw).

Consequence for interpretation: the reference is one annotation per region, the same for every microscope; any misregistration of an other-microscope image against it adds to that image's error. Errors therefore measure the model plus registration plus the shared label, not the model alone.
