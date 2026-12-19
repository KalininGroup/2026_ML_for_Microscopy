# Presentation outline

One scene per evaluation criterion, one per section that has a conclusion or reason and no criterion, and the closing with the transfer between samples. The narration uses only numbers from `comparison.json` and the samples' `report.json`, and each conclusion comes with the state from the ledger.

Requests: brass, "find Cu-rich regions with notable relief and recommend where to measure roughness"; polymer, "find soft domains and recommend where to measure stiffness at high resolution"; wire, "find Nb-rich filaments with notable relief and recommend where to map Sn".

## Scene: feature detection and segmentation

Figures: `brass/figures/features.png`, `polymer/figures/features.png`, `wire/figures/features.png`

Narration:
- brass: pit in se, 1, hypothesis; pit in afm_trace, 1, hypothesis; scratch in afm_trace, 9, hypothesis; region in eds_cube, 2, hypothesis; AFM noise in the band, 1.08, established; notable relief, 0.385, established; relative relief, 3, established; depth of pit 1 in afm_trace, 327, from 316 to 342, hypothesis; depth of scratch 2 in afm_trace, 8.26, from -37.5 to 35.0, hypothesis; depth of scratch 3 in afm_trace, 21.2, from 6.22 to 30.2, hypothesis; depth of scratch 4 in afm_trace, 15.2, from 5.96 to 37.7, hypothesis; depth of scratch 5 in afm_trace, 13.9, from 3.96 to 18.5, hypothesis; depth of scratch 6 in afm_trace, 13.1, from 8.94 to 16.3, hypothesis; depth of scratch 7 in afm_trace, 23.3, from 19.7 to 26.6, hypothesis; depth of scratch 8 in afm_trace, 30.7, from 27.1 to 34.3, hypothesis; depth of scratch 9 in afm_trace, 29.2, from 24.5 to 33.4, hypothesis; depth of scratch 10 in afm_trace, 26.9, from 22.9 to 30.1, hypothesis.
- polymer: scratch in afm_trace, 8, hypothesis; disk in fire_stiffness, 43, hypothesis; domain in fire_stiffness, 16, hypothesis; AFM noise in the band, 6.07, established; notable relief, 0.0703, established; relative relief, 0, established; depth of scratch 0 in afm_trace, 2.60, from 0.579 to 6.13, hypothesis; depth of scratch 1 in afm_trace, 8.27, from 5.07 to 11.8, hypothesis; depth of scratch 2 in afm_trace, 19.3, from 15.8 to 22.7, hypothesis; depth of scratch 3 in afm_trace, 12.4, from 8.53 to 16.6, hypothesis; depth of scratch 4 in afm_trace, 24.5, from 18.2 to 31.0, hypothesis; depth of scratch 5 in afm_trace, 21.2, from 16.4 to 25.7, hypothesis; depth of scratch 6 in afm_trace, 72.5, from 66.6 to 80.1, hypothesis; depth of scratch 7 in afm_trace, 26.8, from 21.0 to 32.4, hypothesis.
- wire: scratch in afm_60, 17, hypothesis; filament in eds_nb_60, 73, hypothesis; relative relief, 2, probable; depth of scratch 0 in afm_60, 201, from 153 to 226, hypothesis; depth of scratch 1 in afm_60, 86.9, from 45.5 to 182, hypothesis; depth of scratch 2 in afm_60, 203, from 168 to 227, hypothesis; depth of scratch 3 in afm_60, 154, from 113 to 180, hypothesis; depth of scratch 4 in afm_60, 196, from 114 to 220, hypothesis; depth of scratch 5 in afm_60, 175, from 92.6 to 301, hypothesis; depth of scratch 6 in afm_60, 98.3, from 31.6 to 193, hypothesis; depth of scratch 7 in afm_60, 73.1, from 42.8 to 145, hypothesis; depth of scratch 8 in afm_60, 205, from 104 to 236, hypothesis; depth of scratch 9 in afm_60, 239, from 203 to 267, hypothesis; depth of scratch 10 in afm_60, 98.6, from 26.9 to 237, hypothesis; depth of scratch 11 in afm_60, 168, from 57.4 to 248, hypothesis; depth of scratch 12 in afm_60, 183, from 108 to 225, hypothesis; depth of scratch 13 in afm_60, 261, from 170 to 298, hypothesis; depth of scratch 14 in afm_60, 151, from 40.3 to 227, hypothesis; depth of scratch 15 in afm_60, 126, from 75.8 to 213, hypothesis; not applicable, noise: afm_60: without retrace, there is no measured noise nor the rule of 3 × noise.

## Scene: EDS-supported material classification

Figures: `brass/figures/materials.png`, `brass/figures/state.png`, `polymer/figures/materials.png`, `polymer/figures/state.png`, `wire/figures/materials.png`, `wire/figures/state.png`

Narration:
- brass: composition classes in the EDS, 2, probable; per-pixel class (channel fusion), 0.114, probable; own phases of bsd_composition × classes of eds_cube (Dice), 0.696, from 0.633 to 0.694, undecidable; bsd_composition uninformative, uninformative, established; state height, 0.993, probable; not applicable, mechanics: the sample configuration has no mechanical channel; not applicable, probe height in 0.0279 to 0.111 µm: afm_trace: σ1 of 0.58 px of the probe, below 1 px.
- polymer: stiffness classes in FIRE, 2, probable; Blind EDS on polymer, 0.00240, established; per-pixel class (channel fusion), 0.968, probable; eds_cube uninformative, uninformative, established; state height, 1.00, established; not applicable, band 0.0279 to 0.111 µm: σ1 of 0.63 px of the grid, below 1 px.
- wire: relative classes in the wire, majority element (fraction ≥ 0.5), established; pixels without signal in the wire EDS, 97, established; Cu and Nb nearly complementary, -0.890, established; Nb₃Sn and Nb not separable, not separable, established; per-pixel class (channel fusion), 1.00, established; state height, 0.111, established; not applicable, band 0.0279 to 0.111 µm: σ1 of 0.47 px of the grid, below 1 px; not applicable, mechanics: the sample configuration has no mechanical channel; not applicable, probe noise in 0.111 to 0.334 µm: afm_60: no retrace; the variance is only from registration, a lower bound; not applicable, probe noise in 0.334 to 1.115 µm: afm_60: no retrace; the variance is only from registration, a lower bound.

## Scene: agreement between BSD-predicted geometry and AFM

Figures: `brass/figures/geometry.png`, `polymer/figures/geometry.png`

Narration:
- brass: the saved height tracks the AFM between 0.0279 and 0.111 µm, 0.295, from 0.266 to 0.342, established; the saved height tracks the AFM between 0.111 and 0.334 µm, 0.599, from 0.554 to 0.647, established; the saved height tracks the AFM between 0.334 and 1.115 µm, 0.466, from 0.247 to 0.657, established; published height, saved, probable.
- polymer: the saved height tracks the AFM between 0.111 and 0.334 µm, 0.859, from 0.676 to 0.985, established; the saved height tracks the AFM between 0.334 and 1.115 µm, 0.945, from 0.782 to 1.03, established; published height, saved, established; not applicable, band 0.0279 to 0.111 µm: σ1 of 0.70 px, below 1 px.
- wire: relief Nb-rich − Cu on the wire, 143, from 133 to 155, established; relief Sn-rich − Cu on the wire, 137, from 126 to 149, established; relief Ta − Cu on the wire, 138, from 127 to 147, established; relief mixed − Cu on the wire, 111, from 101 to 119, established; EDS filaments × high AFM relief (Dice), 0.800, from 0.783 to 0.814, established; not applicable, geometry from BSD: the wire has no BSD.

## Scene: quality of multimodal reasoning

Figures: `brass/figures/states.png`, `polymer/figures/states.png`, `wire/figures/states.png`

Narration:
- brass: registration of afm_trace on saved_height, 15.9, established; registration of eds_cube on bsd_composition, 10.3, undecidable.
- polymer: registration of afm_trace on saved_height, 23.2, probable; registration of se_15kv on se_7kv, 32.0, established.
- wire: wire AFM scale, 0.333, established; registration of afm_60 on se_60, 12.0, established; registration of afm_60 on eds_nb_60, 9.09, established; registration of afm_60 on eds_cu_60, 9.08, established; registration of se_60 on eds_nb_60, 24.0, established; wire AFM position by SE (hypothesis 4), 0.0282, established.

## Scene: measurement plan efficiency and uncertainty report

Figures: `brass/figures/plan.png`, `brass/figures/states.png`, `polymer/figures/plan.png`, `polymer/figures/states.png`, `wire/figures/states.png`

Narration:
- brass: request response, 34, from 34 to 201, undecidable; the recommended plan reaches the targets before the full raster, and with lower Brier, no winner, from 0.0502 to 0.0662, undecidable; the BSD order adds information, no winner, from -0.00272 to 0.00279, undecidable; the interlaced raster reaches the targets before the other rasters, and with lower Brier, wins, from 0.0345 to 0.0542, probable.
- polymer: request response, 0, from 0 to 116, undecidable; not applicable, order from BSD: the request has no applicable relief predicate; the order is the probability of satisfying; not applicable, replay: the replay runs only on brass, by time choice: bringing it to this sample would cost depth on the brass.
- wire: request response, 0, from 0 to 1464, undecidable; not applicable, cost: the metadata of wire do not include eds_pixel: the plan comes out without cost; not applicable, order from BSD: wire does not have the height from the BSD; the order is the probability of satisfying; not applicable, replay: the replay runs only on brass, by time choice: bringing it to this sample would cost depth on the brass.

## Scene: Contrast

Figures: `brass/figures/contrast.png`, `polymer/figures/contrast.png`, `wire/figures/contrast.png`

Narration:
- brass: contrast of se between 0.111 and 0.334 µm: relief, relief, from 0.0646 to 0.182, established; contrast of bsd_composition between 0.111 and 0.334 µm: relief, relief, from 0.0372 to 0.150, established; contrast of se between 0.334 and 1.115 µm: relief, relief, from -0.00633 to 0.133, probable; contrast of bsd_composition between 0.334 and 1.115 µm: relief, relief, from 0.0847 to 0.292, established; contrast of se between 1.115 and 3.345 µm: undecidable, undecidable, from -0.00257 to 0.387, undecidable; contrast of bsd_composition between 1.115 and 3.345 µm: undecidable, undecidable, from 0.633 to 0.821, undecidable; not applicable, band 0.0279 to 0.111 µm: σ1 of 0.0279 µm below the height (0.0482 µm) and composition (0.4444 µm).
- polymer: contrast of se_7kv between 0.111 and 0.334 µm: relief, relief, from 0.00479 to 0.241, established; contrast of se_15kv between 0.111 and 0.334 µm: relief, relief, from 0.0320 to 0.136, established; contrast of bsd_composition between 0.111 and 0.334 µm: relief, relief, from 0.113 to 0.276, established; contrast of se_7kv between 0.334 and 1.115 µm: relief, relief, from -0.0275 to 0.132, probable; contrast of se_15kv between 0.334 and 1.115 µm: relief, relief, from 0.151 to 0.370, established; contrast of bsd_composition between 0.334 and 1.115 µm: relief, relief, from 0.419 to 0.598, established; contrast of se_7kv between 1.115 and 3.345 µm: undecidable, undecidable, from -0.316 to 0.0111, undecidable; contrast of se_15kv between 1.115 and 3.345 µm: relief, relief, from -0.0695 to 0.182, probable; contrast of bsd_composition between 1.115 and 3.345 µm: relief, relief, from 0.202 to 0.660, established; not applicable, band 0.0279 to 0.111 µm: σ1 of 0.0279 µm below the grid (0.0400 µm) and height (0.0440 µm); not applicable, composition: the material comes from fire_stiffness, which does not measure composition.
- wire: contrast of se_60 between 0.111 and 0.334 µm: both, both, from 0.350 to 0.439, established; contrast of se_60 between 0.334 and 1.115 µm: both, both, from 0.818 to 0.870, established; contrast of se_60 between 1.115 and 3.345 µm: composition, composition, from 0.805 to 0.887, established; not applicable, band 0.0279 to 0.111 µm: σ1 of 0.0279 µm below the grid (0.0600 µm), height (0.0400 µm) and composition (0.0600 µm).

## Scene: Transfer between samples: channels and scales

Figures: `brass/figures/states.png`, `polymer/figures/states.png`, `wire/figures/states.png`

Narration:
- brass: conclusions by state: established, 11; probable, 6; undecidable, 7; hypothesis, 14. Channels cited: afm_retrace (established 1); afm_trace (established 6, probable 2, undecidable 2, hypothesis 10); bsd_composition (established 1, probable 1); bsd_quadrants (established 3); eds_cube (probable 2, undecidable 2); saved_height (established 3, probable 1). By scale: 0.01 to 0.1 µm (established 1, probable 1, hypothesis 3); 0.1 to 1 µm (established 5, probable 2, undecidable 1, hypothesis 1); 1 to 10 µm (established 5, probable 3, undecidable 6, hypothesis 10). Brief outputs that do not apply: mechanical response (mechanics: the sample configuration has no mechanical channel).
- polymer: conclusions by state: established, 16; probable, 5; undecidable, 2; hypothesis, 11. Channels cited: afm_retrace (established 1); afm_trace (established 9, probable 2, undecidable 1, hypothesis 8); bsd_quadrants (established 2); eds_cube (established 2, probable 1); fire_stiffness (probable 2); fire_topography (established 1); saved_height (established 2). By scale: 0.01 to 0.1 µm (established 1, probable 2, hypothesis 3); 0.1 to 1 µm (established 7, probable 1); 1 to 10 µm (established 8, probable 2, undecidable 2, hypothesis 8). Brief outputs that do not apply: none.
- wire: conclusions by state: established, 20; probable, 1; undecidable, 1; hypothesis, 18. Channels cited: afm_60 (established 4, probable 1, hypothesis 16); eds_nb_60 (established 4). By scale: 0.01 to 0.1 µm (established 7, hypothesis 2); 0.1 to 1 µm (established 7); 1 to 10 µm (established 6, probable 1, undecidable 1, hypothesis 16). Brief outputs that do not apply: geometry from BSD compared to AFM (geometry from BSD: the wire has no BSD); mechanical response (mechanics: the sample configuration has no mechanical channel).
