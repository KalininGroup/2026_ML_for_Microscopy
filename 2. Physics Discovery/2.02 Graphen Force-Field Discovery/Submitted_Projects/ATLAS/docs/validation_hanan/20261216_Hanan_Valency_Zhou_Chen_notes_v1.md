# Valency literature notes — Zhou 2012 (PRL) & Chen 2016 (ACS Nano)
Author: Hanan Absike (ATLAS team, Challenge 2.2)
Date: 2026-12-16
Source log: Literature_Extraction/20261215_Daniel_Valency_SiC3_search_log_v1.md (team Drive)

---

## 1. Zhou et al., Phys. Rev. Lett. 109, 206803 (2012)
**Title:** Direct Determination of the Chemical Bonding of Individual Impurities in Graphene
**DOI:** 10.1103/PhysRevLett.109.206803
**Method:** Aberration-corrected STEM-ADF (60 kV) + atomically resolved EELS/ELNES + first-principles DFT.

### Key findings relevant to ATLAS
- **SiC₃ (threefold coordination, single vacancy):** Si adopts **sp³-like hybridization** and is displaced **≈ 0.5 Å out of the graphene plane** (DFT relaxed structure, Fig. 3(a), p. 3).
- **SiC₄ (fourfold coordination, double vacancy):** Si remains **practically in the graphene plane** and shows **sp²d-like hybridization** (Fig. 3(a), p. 3; Fig. 4, p. 4).
- The electronic difference is supported by the contribution of Si 3d orbitals, especially the **3dxy** orbital (Fig. 4, p. 4).
- N atoms can sometimes replace one of the C neighbours bonded to Si in both 3- and 4-fold configurations (Fig. 1).

### Numbers / figures to cite
- Out-of-plane displacement for SiC₃: **≈ 0.5 Å** — Fig. 3(a) caption, p. 3.
- SiC₄: **practically planar** — Fig. 3(a), p. 3.
- **No explicit numerical Si–C bond length is reported in pages 2–4.** Do not attribute a Si–C bond length to Zhou 2012 from this paper.
- Hybridization: SiC₃ = **sp³**; SiC₄ = **sp²d** — Figs. 2–4.
- Note: our Morse model uses **0.67 Å** height, which comes from Report 3 / DFT literature, **not from Zhou 2012**. The Zhou value (~0.5 Å) is a different DFT calculation and should not be presented as a direct validation of 0.67 Å.

---

## 2. Chen et al., ACS Nano (2016)
**Title:** Elongated Silicon–Carbon Bonds at Graphene Edges
**DOI:** 10.1021/acsnano.5b06050
**Method:** Aberration-corrected TEM (80 kV), in situ heating at **800 °C** to reduce chemical etching; DFT models + multislice image simulations; >500 AC-TEM images.

### Key findings relevant to ATLAS
- Si bonded to **graphene edges** shows **elongated Si–C bonds** and **reduced out-of-plane distortion** compared with bulk substitutional Si.
- At armchair edges, Si stabilizes **pentagon** configurations; at zigzag edges, tetragonal/zigzag structures.
- Extended linear arrays of Si at edges are energetically favorable due to inter-Si interactions (relevant to our 26% pair / 6% cluster sightings).
- Edge Si–C bonds are **much longer than bulk SiC₃ projected** (~1.59–1.63 Å) — this is why our frames' edge sites (median ~1.71 Å) and pairs (median ~2.15 Å) do not follow the isolated SiC₃ curve.

### Measured and DFT numbers (with figure/table references)

**Armchair edge — pentagonal Si configuration (Fig. 2a–c, p. 3):**
- TEM Si–C bond length: **1.94 ± 0.10 Å (194 ± 10 pm)**
- DFT model: **1.93 Å (193 pm)**
- Image simulation: **1.86 Å (186 pm)**
- Angle between two Si–C bonds: **93 ± 4°** (TEM), 92° (simulation)
- DFT binding energy: **5.08 eV**
- Stability: pentagonal configuration observed in 6 continuous frames (~1 min) without migration

**Zigzag edge — tetragonal configuration (Fig. 3a–c, p. 3):**
- TEM inset Si–C bonds: **1.80–1.85 Å (180, 185 pm)**
- DFT model: **1.96 Å (196 pm)**; simulation: **1.80 Å (180 pm)**

**Near-edge substitutional Si (Fig. 4, p. 4):**
- Measured Si–C bonds (Fig. 4c): **1.77–1.84 Å (177, 179, 184 pm)**
- Inset (Fig. 4f): **1.76–1.88 Å**
- DFT model (Fig. 4g): **1.75 Å (175 pm)**
- **Out-of-plane height (Fig. 4i): 1.20 Å (120 pm)** above the plane
- Multislice simulation (Fig. 4h): 1.53 Å apparent

**Substitutional hexagonal configuration (Fig. 2d, p. 2):**
- Si–C bonds shown: **1.85–1.88 Å (185, 188 pm)**
- Surrounding C–C bonds: 1.35–1.45 Å

**Extended pentagonal array (Fig. 2e–f):**
- Si–C bonds: **1.84–1.92 Å (184, 192, 192, 188, 190, 191 pm)**

**Pentagon vs hexagon occurrence (Fig. 2g):**
- Pentagon configuration: dominant (~95–100% of frames)
- Hexagon configuration: rare (~5%)

### Why this matters for our Model vs Experiment table
- Our frames have **30% edge sites** and **26% pairs**, and only 27 % SiC₃.
- Chen 2016 shows edge-bonded Si has **elongated Si–C bonds (1.8–1.94 Å)** and **reduced out-of-plane distortion** compared with bulk substitutional Si.
- Near-edge substitutional Si has a height of **1.20 Å** (vs ~0.5 Å for SiC₃ from Zhou, ~0.67–0.73 Å in our DFT/Morse model).
- This explains why our frames' edge-site median (~1.71 Å) and pair distance (~2.15 Å) deviate from the isolated SiC₃ curve (~1.59–1.63 Å projected): they are different chemical environments, not failures of the Si–C pair potential.

---

## 3. Comparison with our ATLAS numbers

| Quantity | Zhou 2012 | Chen 2016 | Our DFT/MACE | Our STEM frames |
|---|---|---|---|---|
| SiC₃ out-of-plane height | ~0.5 Å (DFT, Fig. 3a) | — | 0.73 Å (QE), 0.87 Å (MACE), 0.755 Å (GPAW) | 0.67 Å (Morse model, Report 3) |
| SiC₄ out-of-plane height | practically 0 Å (planar) | — | ~0 (planar) | — |
| SiC₃ projected Si–C | not given | — | 1.598 Å (QE), 1.597 Å (GPAW) | 1.593 Å (strict, n=103); 1.632 Å (anchors) |
| Armchair-edge pentagon Si–C | — | 1.94 ± 0.10 Å (TEM), 1.93 Å (DFT) | — | edge median ~1.71 Å |
| Near-edge substitutional height | — | 1.20 Å (Fig. 4i) | — | — |
| Hybridization SiC₃ | sp³ | — | — | — |
| Hybridization SiC₄ | sp²d (planar) | — | — | — |

---

## 4. References
- Zhou, W. et al. Direct Determination of the Chemical Bonding of Individual Impurities in Graphene. Phys. Rev. Lett. 109, 206803 (2012). DOI: 10.1103/PhysRevLett.109.206803.
- Chen, Q. et al. Elongated Silicon–Carbon Bonds at Graphene Edges. ACS Nano (2016). DOI: 10.1021/acsnano.5b06050.