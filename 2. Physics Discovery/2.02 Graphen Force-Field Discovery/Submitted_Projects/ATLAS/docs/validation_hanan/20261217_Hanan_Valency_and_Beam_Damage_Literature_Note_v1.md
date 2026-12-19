# Valency Literature Search + Beam Damage Note (ATLAS, Challenge 2.2)  
Author: Hanan Absike  
Date: 2026-12-17

## 1. Valency literature workflow  
We used Valency (MCP connector) to identify relevant papers beyond the initial set, followed by structured extraction into CSV/notes:  
- Daniel's Valency search log (SiC3) found 6 new relevant papers.  
- Hanan extracted key numbers from Zhou 2012 (SiC3 sp3, ~0.5 Å out-of-plane; SiC4 planar sp2d) and Chen 2016 (edge pentagon Si–C 1.94 ± 0.10 Å TEM / 1.93 Å DFT; near-edge height 1.20 Å).  
- Additional papers: Nieman 2017 (SiC4 corrugated ±0.2 Å), Hage 2020 (Si in-plane vibration 55 meV; 52 meV for 13-atom fragment), Kalosakas 2013 (C–C Morse parameters).  
- Outputs: `20261216_Hanan_Valency_Zhou_Chen_notes_v1.md`, `20261216_Hanan_Literature_Summary_v1.csv`, and extraction notebook.

## 2. Beam damage and why early frames matter  
Analysis of the 50 STEM frames (Report 2 / QC):  
- Intact graphene hexagons drop from 89% (frame 1) to 39% (frame 50), ~0.2% atoms lost per frame, consistent with published 100 kV beam damage rates.  
- Motion in the frames is not thermal (if interpreted as thermal, it would imply ~4,000–6,000 K); it is beam-induced motion/damage.  
- Consequence: the sample changes while measured. Only frames 1–6 (whole) and QC-marked patches up to frame 32 are reliable; heavy atoms are used only as stable anchors (≥3 consecutive frames, 36 total; 28 starting in frames 1–32).  
- This QC-first step is essential before any force-law fit: fitting the raw coordinates would learn beam damage instead of equilibrium physics.

## 3. Takeaway  
Valency accelerated literature retrieval and cross-checking of DFT/TEM reference values; the beam-damage literature/QC explains why the frames constrain equilibrium geometry only, while depth and stiffness require DFT/EELS/phonons.