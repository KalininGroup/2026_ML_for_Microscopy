# Script for sample brass

One scene per report section. The narration uses only numbers from `report.json`.

## Scene 1: Summary and next step

Figure: none; the screen shows the section table
Narration: the request is "find Cu-rich regions with notable relief and recommend where to measure roughness". The ledger holds 38 conclusions; established: 11; hypothesis: 14; probable: 6; undecidable: 7. The next step is eds_block on Cu-rich, for 4.50 s.
## Scene 2: Registration and contradictions with the metadata

Figure: none; the screen shows the section table
Narration: 2 contradictions with the metadata. Registration of afm_trace on saved_height: 15.9; established. Registration of eds_cube on bsd_composition: 10.3; undecidable. 

## Scene 3: Materials and sample state

Figure: `figures/materials.png`, `figures/state.png`
Narration: Composition classes in the eds: 2; probable. Per-pixel class (channel fusion): 0.114; probable. Own phases of bsd_composition × classes of eds_cube (dice): 0.696, from 0.633 to 0.694; undecidable. Bsd_composition uninformative: uninformative; established. State height: 0.993; probable. 

## Scene 4: Contrast

Figure: `figures/contrast.png`
Narration: Contrast of se between 0.111 and 0.334 µm: relief: relief, from 0.0646 to 0.182; established. Contrast of bsd_composition between 0.111 and 0.334 µm: relief: relief, from 0.0372 to 0.150; established. Contrast of se between 0.334 and 1.115 µm: relief: relief, from -0.00633 to 0.133; probable. Contrast of bsd_composition between 0.334 and 1.115 µm: relief: relief, from 0.0847 to 0.292; established. Contrast of se between 1.115 and 3.345 µm: undecidable: undecidable, from -0.00257 to 0.387; undecidable. Contrast of bsd_composition between 1.115 and 3.345 µm: undecidable: undecidable, from 0.633 to 0.821; undecidable. 

## Scene 5: Geometry: BSD and AFM

Figure: `figures/geometry.png`
Narration: The saved height tracks the afm between 0.0279 and 0.111 µm: 0.295, from 0.266 to 0.342; established. The saved height tracks the afm between 0.111 and 0.334 µm: 0.599, from 0.554 to 0.647; established. The saved height tracks the afm between 0.334 and 1.115 µm: 0.466, from 0.247 to 0.657; established. Published height: saved; probable. 

## Scene 6: Features and relief

Figure: `figures/features.png`
Narration: Pit in se: 1; hypothesis. Pit in afm_trace: 1; hypothesis. Scratch in afm_trace: 9; hypothesis. Region in eds_cube: 2; hypothesis. Afm noise in the band: 1.08; established. Notable relief: 0.385; established. Relative relief: 3; established. Depth of pit 1 in afm_trace: 327, from 316 to 342; hypothesis. Depth of scratch 2 in afm_trace: 8.26, from -37.5 to 35.0; hypothesis. Depth of scratch 3 in afm_trace: 21.2, from 6.22 to 30.2; hypothesis. Depth of scratch 4 in afm_trace: 15.2, from 5.96 to 37.7; hypothesis. Depth of scratch 5 in afm_trace: 13.9, from 3.96 to 18.5; hypothesis. Depth of scratch 6 in afm_trace: 13.1, from 8.94 to 16.3; hypothesis. Depth of scratch 7 in afm_trace: 23.3, from 19.7 to 26.6; hypothesis. Depth of scratch 8 in afm_trace: 30.7, from 27.1 to 34.3; hypothesis. Depth of scratch 9 in afm_trace: 29.2, from 24.5 to 33.4; hypothesis. Depth of scratch 10 in afm_trace: 26.9, from 22.9 to 30.1; hypothesis. 

## Scene 7: Response to request, plan and efficiency

Figure: `figures/plan.png`
Narration: Request response: 34, from 34 to 201; undecidable. The recommended plan reaches the targets before the full raster, and with lower brier: no winner, from 0.0502 to 0.0662; undecidable. The bsd order adds information: no winner, from -0.00272 to 0.00279; undecidable. The interlaced raster reaches the targets before the other rasters, and with lower brier: wins, from 0.0345 to 0.0542; probable. 

## Scene 8: Sample capabilities

Figure: none; the screen shows the section table
Narration: 6 channels support conclusions for this sample; 12 of the 38 conclusions do not yet publish each channel's contribution.

## Scene 9: Uncertainty table

Figure: `figures/states.png`
Narration: each row of the table is a conclusion, with value, interval, channels, and state. Established: 11. Hypothesis: 14. Probable: 6. Undecidable: 7.
