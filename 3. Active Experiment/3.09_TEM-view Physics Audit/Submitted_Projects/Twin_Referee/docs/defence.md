# Physics defence sheet

For each law that TEM-view breaks: the law, the allowed range and what it rests on, where the referee applies it, what TEM-view
gave in 20 repeat audits, and what TEM-view's own documentation says. Written by `scripts/defence_sheet.py` from
`twin_referee/laws.py`, `evidence/claims.json` and `evidence/valency/provenance.json`. Only the documentation notes are written by
hand; they were checked against TEM-view's README at commit 54f8bba, and the line numbers refer to it.

## 1. Heated atoms gain weight: contradicts its documentation

- **Law:** Heating a thin crystal dims its main diffraction spots. Allowed: the dimming on heating over the dimming single scattering predicts, between 0.3 and 2.
- **Why that range:** Full multislice (abTEM) gives 0.4 to 1.0 times the simple law up to 3 nm; above that a real crystal can go either way, so the law is not applied there. Sources: [Peng, J. Electron Microsc. 54, 199 (2005)](https://pubmed.ncbi.nlm.nih.gov/16076864/); [Gao and Peng, Acta Cryst. A 55, 926 (1999)](https://pubmed.ncbi.nlm.nih.gov/10927302/).
- **Applied to:** SrTiO3 and Si; 1 to 3 nm thick; 80, 200 and 300 kV; heated to 600 to 1200 K. Outside this the referee refuses the experiment.
- **TEM-view, 20 repeat audits:**
  - Heating 2 nm of SrTiO3 from 293 to about 1000 K (200 kV) changes its inner diffraction spots by this factor: x1.189 in 20 experiments; expected x0.879 (single scattering) (`evidence/repeats/original_*`)
  - Same, SrTiO3 3 nm at 80 kV: x1.181 in 20 experiments; expected x0.878 (single scattering) (`evidence/repeats/original_*`)
  - Same, Si 2 nm at 300 kV: x1.151 in 20 experiments; expected x0.911 (single scattering) (`evidence/repeats/original_*`)
- **TEM-view's own documentation:** README line 24 says the atomic-vibration model (Einstein model, rms amplitude from 0.047 A at zero point to 0.15 A at 1,000 K) gives atom width and Debye-Waller damping in images, diffraction and CBED.

## 1, same cause. Composition changes with zoom: not documented

- **Law:** Composition from X-rays does not depend on the zoom. Allowed: the O/Si ratio in the small field over the ratio in a 20 nm field, between 0.83 and 1.2.
- **Why that range:** Ordinary quantification is good to about 10 %; 20 % was the limit set before the first run. Sources: [Watanabe and Williams, J. Microsc. 221, 89 (2006)](https://pubmed.ncbi.nlm.nih.gov/16499549/).
- **Applied to:** fields of view 3 to 30 nm, against 20 nm. Outside this the referee refuses the experiment.
- **TEM-view, 20 repeat audits:**
  - O/Si from X-rays in a 3 nm field, as a multiple of the true ratio (20 nm field gives x1.00): x1.33 to 1.40 in 20 experiments; BROKEN 20 (`evidence/repeats/original_*`)
  - O/Si from X-rays in a 5 nm field, as a multiple of the true ratio (20 nm field gives x1.00): x1.26 to 1.33 in 20 experiments; BROKEN 20 (`evidence/repeats/original_*`)
  - O/Si from X-rays in a 12 nm field, as a multiple of the true ratio (20 nm field gives x1.00): x0.97 to 1.05 in 20 experiments; holds 20 (`evidence/repeats/original_*`)
- **TEM-view's own documentation:** Nothing found.

## 2. No shot noise for scripts: contradicts its documentation, for scripted images

- **Law:** Fewer electrons give a noisier image. Allowed: the image noise over Poisson noise for the same number of electrons, between 0.8 and 2.5.
- **Why that range:** No detector beats Poisson counting (1.0, with 20 % slack); 2.5 allows a detector that catches one electron in six. Sources: [Lee et al., Ultramicroscopy 145, 3 (2014)](https://pubmed.ncbi.nlm.nih.gov/24566042/).
- **Applied to:** TEM, STEM; gold on carbon and SrTiO3 and Si; 1 to 2000 e/A2. Outside this the referee refuses the experiment.
- **TEM-view, 20 repeat audits:**
  - Image noise, TEM gold at 20 e/A2, % of the mean: 0.00 %; expected 50.1 % for a perfect detector, more for a real one (`evidence/repeats/original_*`)
  - Image noise, TEM SrTiO3 at 400 e/A2, % of the mean: 0.00 %; expected 11.2 % for a perfect detector, more for a real one (`evidence/repeats/original_*`)
  - Image noise, STEM SrTiO3 at 100 e/A2, % of the mean: 0.00 %; expected 22.4 % for a perfect detector, more for a real one (`evidence/repeats/original_*`)
  - TEM, STEM, diffraction and 4D-STEM arrays are identical at 0.5 and 20000 e/A2 (realistic mode, scripted): True for all four (`findings/02-no-shot-noise.md`)
- **TEM-view's own documentation:** README line 92 says the realistic view has Poisson shot noise, grayscale detectors and accumulating counts. A script that asks for realistic mode gets identical images at 0.5 and 20,000 e/A2, and the autofocus scorer's "dose used" reads 0 in all 360 scored runs (evidence/m1/dose_tables.json).

## 3. Damage stops outside imaging: partly documented

- **Law:** The beam does the same damage whichever detector is in use. Allowed: the atoms lost over the atoms lost in TEM with the same beam, between 0.5 and 2.
- **Why that range:** Same beam, same dose: equal within counting error. A factor of two is generous. Sources: [Meyer et al., Phys. Rev. Lett. 108, 196102 (2012)](https://arxiv.org/abs/1203.2372).
- **Applied to:** STEM, diffraction, EDS, EELS, CBED, off-axis holography; 200 and 300 kV; 1000 to 20000 e/A2. Outside this the referee refuses the experiment.
- **TEM-view, 20 repeat audits:**
  - Graphene atoms lost in diffraction at 200 kV, 10000 e/A2, %: 0.0 %; expected 9.0 %, as in TEM mode with the same beam (`evidence/repeats/original_*`)
  - Graphene atoms lost in EELS at 300 kV, 20000 e/A2, %: 0.0 %; expected 22.0 %, as in TEM mode with the same beam (`evidence/repeats/original_*`)
  - Graphene atoms lost in STEM at 200 kV, 10000 e/A2, %: 7.5 to 9.9 %; expected 8.3 %, as in TEM mode with the same beam (`evidence/repeats/original_*`)
  - Atoms lost in diffraction, CBED, EDS, EELS and Ronchigram mode at 200 kV: 0 of 2495 in each of five runs (TEM lost 193 to 239, STEM 182 to 233) (`findings/03-damage-stops.md`)
- **TEM-view's own documentation:** README line 14 says that above about 86 kV the beam knocks carbon atoms out of graphene in TEM/STEM. Nothing says the other modes are free of damage, so the finding is about what an agent or a student learns from them.

## 4. The probe stays sharp: partly documented

- **Law:** A lens and gun with a wide energy spread blur the scanning probe. Allowed: the fall in lattice contrast over the fall that wave optics predicts, between 0.6 and 1.4.
- **Why that range:** Wave optics averaged over the focal spread; 40 % slack for specimen effects. Sources: [Kuramochi et al., Ultramicroscopy 110, 36 (2009)](https://pubmed.ncbi.nlm.nih.gov/19818560/).
- **Applied to:** 80, 200 and 300 kV; convergence 15 to 35 mrad; Cc 2 to 10 mm; energy spread 1 to 3 eV. Outside this the referee refuses the experiment.
- **TEM-view, 20 repeat audits:**
  - Fall in lattice contrast of STEM dark-field images at 80 kV (Cc 3 mm, spread 1.5 eV), %: 0.0 %; wave optics expects 79 % (Cc 3 mm, energy spread 1.5 eV) (`evidence/repeats/original_*`)
  - Fall in lattice contrast of STEM dark-field images at 200 kV (Cc 5 mm, spread 2 eV), %: 0.0 %; wave optics expects 86 % (Cc 5 mm, energy spread 2 eV) (`evidence/repeats/original_*`)
- **TEM-view's own documentation:** README line 48: the calibration table lists energy spread, Cc and focal spread under TEM and in-line holography only.

## 5. Thickness vanishes: not documented

- **Law:** A thicker crystal scatters more electrons onto the dark-field detector. Allowed: the thick-over-thin dark-field ratio over the multislice ratio, between 0.6 and 1.6.
- **Why that range:** Full multislice (abTEM) with the twin's own detector angles; experiments match such simulations closely up to 120 nm. Sources: [LeBeau et al., Phys. Rev. Lett. 100, 206101 (2008)](https://pubmed.ncbi.nlm.nih.gov/18518557/).
- **Applied to:** a thin crystal of 5 to 20 nm; against a thick one of 20 to 80 nm. Outside this the referee refuses the experiment.
- **TEM-view, 20 repeat audits:**
  - Dark-field signal, 20 nm over 5 nm of SrTiO3: x1.00; expected x3.54 (full multislice) (`evidence/repeats/original_*`)
  - Dark-field signal, 40 nm over 10 nm of SrTiO3: x1.00; expected x3.15 (full multislice) (`evidence/repeats/original_*`)
  - Dark-field signal, 80 nm over 20 nm of SrTiO3: x1.00; expected x3.10 (full multislice) (`evidence/repeats/original_*`)
  - Expected dark-field signal, 80 nm over 5 nm: x11.0 (x3.54 times x3.1) (`evidence/repeats/original_*`)
- **TEM-view's own documentation:** Nothing found in the README. The exported arrays are labelled in arbitrary units in js/export.js; nothing says that each dark-field image is scaled to its own maximum.

## 6. Damage rises too fast: not documented

- **Law:** Knock-on damage grows only slowly from 200 to 300 kV. Allowed: the rise in damage from 200 to 300 kV over the rise the cross-sections predict, between 0.5 and 2.
- **Why that range:** McKinley-Feshbach cross-sections with the 21.14 eV threshold of Susi et al.; a factor of two is generous. Sources: [Meyer et al., Phys. Rev. Lett. 108, 196102 (2012)](https://arxiv.org/abs/1203.2372); [Susi et al., Nat. Commun. 7, 13040 (2016)](https://pubmed.ncbi.nlm.nih.gov/27721420/).
- **Applied to:** TEM, STEM; 2000 to 20000 e/A2. Outside this the referee refuses the experiment.
- **TEM-view, 20 repeat audits:**
  - Damage rate at 300 kV over 200 kV, TEM: x2.38 to 2.88 in 20 experiments; expected 1.13 x (McKinley-Feshbach: 16.4 and 14.5 barn); per experiment BROKEN 15, undecided 5 (`evidence/repeats/original_*`)
  - Damage rate at 300 kV over 200 kV, STEM: x2.45 to 2.90 in 20 experiments; expected 1.13 x (McKinley-Feshbach: 16.4 and 14.5 barn); per experiment BROKEN 16, undecided 4 (`evidence/repeats/original_*`)
- **TEM-view's own documentation:** README line 14 gives the threshold, about 86 kV; nothing describes how fast damage grows above it. Fix 06 uses the same McKinley-Feshbach formula as the law, so a pass after the fix shows consistency, not independent proof.

## Where every limit comes from

Valency MCP found each reference with the search stored beside its law in `twin_referee/laws.py`. All 14 searches were run again
on 17 December 2026 to record a request id for each; every cited paper is in the top five of its own search.

| Laws | Reference | Rank in its search | Valency request id |
| --- | --- | --- | --- |
| heating | [Peng, J. Electron Microsc. 54, 199 (2005)](https://pubmed.ncbi.nlm.nih.gov/16076864/) | 1 of 5 | `758778efab7943139fa86e19560e7cb1` |
| heating | [Gao and Peng, Acta Cryst. A 55, 926 (1999)](https://pubmed.ncbi.nlm.nih.gov/10927302/) | 4 of 5 | `758778efab7943139fa86e19560e7cb1` |
| shot_noise | [Lee et al., Ultramicroscopy 145, 3 (2014)](https://pubmed.ncbi.nlm.nih.gov/24566042/) | 1 of 5 | `36a480e24d7b489c962caa2ee7d7f2d8` |
| damage_any_mode, damage_threshold, damage_voltage | [Meyer et al., Phys. Rev. Lett. 108, 196102 (2012)](https://arxiv.org/abs/1203.2372) | 1 of 5 | `67159527e41c400daab34293a3c187ee` |
| damage_threshold, damage_voltage | [Susi et al., Nat. Commun. 7, 13040 (2016)](https://pubmed.ncbi.nlm.nih.gov/27721420/) | 1 of 5 | `84d241fefc624e4095d70375c84a5671` |
| radiolysis_voltage | [Egerton, Microsc. Res. Tech. 75, 1550 (2012)](https://pubmed.ncbi.nlm.nih.gov/22807142/) | 1 of 5 | `430be93a71bb45d19780bb8bab142681` |
| radiolysis_voltage | [Yoshida et al., Microscopy (2023), doi:10.1093/jmicro/dfac068](https://pubmed.ncbi.nlm.nih.gov/36495192/) | 4 of 5 | `78580f06df5d481ab8f2906984be6da5` |
| probe_blur | [Kuramochi et al., Ultramicroscopy 110, 36 (2009)](https://pubmed.ncbi.nlm.nih.gov/19818560/) | 1 of 5 | `3248a6a423be40738c7757314267cbd2` |
| info_limit | [Barthel and Thust, Phys. Rev. Lett. 101, 200801 (2008)](https://pubmed.ncbi.nlm.nih.gov/19113326/) | 5 of 5 | `6bfc43ad34cb433fb27dc1e6c848efeb` |
| thon_rings | [Mindell and Grigorieff, J. Struct. Biol. 142, 334 (2003)](https://pubmed.ncbi.nlm.nih.gov/12781660/) | 2 of 5 | `cbb51b96ef1a43e3902f3202bb6a9de6` |
| lattice_spacing | [Czigany and Kis, Microsc. Res. Tech. 86, 144 (2023)](https://pubmed.ncbi.nlm.nih.gov/36069159/) | 1 of 5 | `294b1521b07f48449906e94a8e2277ba` |
| haadf_thickness | [LeBeau et al., Phys. Rev. Lett. 100, 206101 (2008)](https://pubmed.ncbi.nlm.nih.gov/18518557/) | 1 of 5 | `dfea912ccb404d629200f3095355692f` |
| z_contrast | [Treacy, Microsc. Microanal. 17, 847 (2011)](https://pubmed.ncbi.nlm.nih.gov/22051035/) | 2 of 5 | `1d148bb254b44c10a9c6ccab6db21f6e` |
| z_contrast | [Krivanek et al., Nature 464, 571 (2010)](https://pubmed.ncbi.nlm.nih.gov/20336141/) | 5 of 5 | `1d148bb254b44c10a9c6ccab6db21f6e` |
| composition_zoom | [Watanabe and Williams, J. Microsc. 221, 89 (2006)](https://pubmed.ncbi.nlm.nih.gov/16499549/) | 1 of 5 | `be11d327f9214f209dd807ede67af1da` |
| eels_thickness | [Malis, Cheng and Egerton, J. Electron Microsc. Tech. 8, 193 (1988)](https://pubmed.ncbi.nlm.nih.gov/3246607/) | 1 of 5 | `fd8014c86e704ba9a46d726a54d0d8af` |
