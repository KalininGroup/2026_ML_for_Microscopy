# SEM Physics, HCCI Metallurgy, and Microscopy Lesson 2

> **Author:** Worker 3 (Research & Words) — written for first-year CS students with no prior microscopy or ML background.
> **Rule followed:** Every physics/metallurgy claim names its source; every dataset number comes from the repo's own files (`data/selection.csv`, `data/processed/index.json`, `data/raw/Classes.txt`, `results/public*/roi_results.csv`). Hypotheses that still need code verification are explicitly labeled **Hypothesis to test**.

---

## 1. How a Scanning Electron Microscope (SEM) Builds a Picture

Unlike an optical microscope (which shines light onto a sample and looks at the whole field at once through lenses), a **Scanning Electron Microscope (SEM)** focuses a tiny beam of high-energy electrons onto **one point at a time** and sweeps ("rasters") it line-by-line across a rectangular area, like reading a page of text [Goldstein et al., 2018].

In our dataset, all 48 selected images were acquired on a **Helios NanoLab** SEM at an accelerating voltage of **10,000 V (10 kV)** [Bachmann et al., 2026; `data/README.md`].

When the 10 kV primary electron beam hits the metal surface, electrons enter a teardrop-shaped region called the **interaction volume** and kick out different kinds of signals [Goldstein et al., 2018]. Two detectors catch two very different electron signals at each pixel: **SE** and **BSE**.

---

## 2. Microscopy Lesson 2: Why SE and BSE Images Look Different

| Property | Secondary Electrons (**SE**) | Backscattered Electrons (**BSE**) |
|---|---|---|
| **How they are made** | Low-energy electrons (< 50 eV) knocked loose from sample atoms by inelastic collisions [Goldstein et al., 2018] | High-energy primary beam electrons that bounce back out via elastic scattering off atomic nuclei [Goldstein et al., 2018] |
| **How deep they come from** | Very shallow: top **~1–10 nm** of the surface [Goldstein et al., 2018] | Much deeper inside the sample (hundreds of nm at 10 kV) [Goldstein et al., 2018] |
| **What makes a pixel bright?** | **Surface shape (topography)**: tilted surfaces, sharp corners, raised edges, and electrically charged dust particles emit far more SE [Goldstein et al., 2018] | **Material composition (atomic number $Z$)**: heavier atoms (higher $Z$) bounce back more electrons and look brighter; lighter atoms (lower $Z$) look darker [Goldstein et al., 2018] |
| **What it is great at showing in our images** | Raised carbide borders (bright glowing edge halos), surface scratches, dust particles, and carbon contamination boxes | Clean compositional contrast between Cr-rich eutectic carbides (darker) and the Fe-rich metallic matrix (brighter) |
| **Main weakness for measuring carbide %** | Sensitive to surface-only artifacts (thin carbon contamination boxes, uneven etching, charging dust); carbide vs. matrix gray levels are weak and can even invert (`AsCast_Detail_Vilella`) | Still affected by deep etched boundary trenches (which trap electrons and look black) and by specimen-to-specimen brightness/contrast drift |

### Plain-language analogy
- Think of **SE** like shining a flashlight sideways across a bumpy floor: it highlights every ridge, step, scratch, and speck of dust on the very top surface—even a microscopic smudge—without telling you much about what material is underneath.
- Think of **BSE** like weighing the atoms underneath the surface: it mostly ignores ultra-thin surface smudges and tells you "heavy atoms (bright) vs. lighter atoms (dark)."

---

## 3. Why Eutectic Carbides Are Darker Than the Matrix in BSE

In all 12 of our regions, across all 3 specimens and both dwell times, eutectic carbides are **darker** than the surrounding metallic matrix in BSE (`DECISIONS.md`, verified across all 12 views). Here is the exact physics behind why:

1. **Backscatter yield rises with atomic number ($Z$).** In Goldstein et al. [2018, Ch. 2], the backscattered electron coefficient $\eta = n_{\text{BSE}} / n_0$ increases monotonically with atomic number $Z$. For a compound or alloy, Castaing's rule estimates $\eta$ as a **weight-fraction-weighted average** of the constituent elements: $\eta_{\text{comp}} \approx \sum w_i \eta_i$ (and similarly mean atomic number $\bar{Z} = \sum w_i Z_i$) [Goldstein et al., 2018].
2. **Compare the atoms in each phase of high-chromium cast iron (26 wt.% Cr):**
   - **Iron (Fe):** $Z = 26$
   - **Chromium (Cr):** $Z = 24$
   - **Carbon (C):** $Z = 6$ (much lighter!)
   - **The metallic matrix** (austenite or martensite) is mostly **Fe** ($Z=26$) with some dissolved **Cr** ($Z=24$) and very little carbon (< 2 wt.%), so its mean atomic number $\bar{Z}$ sits close to **~25–26** (brighter in BSE).
   - **Eutectic carbides** in high-chromium cast iron are chromium-rich **$M_7C_3$** carbides (specifically $(\text{Cr,Fe})_7\text{C}_3$), which pack roughly **8–9 wt.% light carbon ($Z=6$)** alongside more Cr ($Z=24$) than Fe ($Z=26$) [HCCI BSE literature; Bachmann et al., 2026]. That large share of light carbon plus lower-$Z$ chromium pulls $\bar{Z}$ down to roughly **~22–23**, noticeably below the Fe-rich matrix.
3. **Result:** Eutectic $M_7C_3$ carbides bounce back fewer primary electrons than the Fe-rich matrix, so they appear **consistently darker** in BSE.

### Why a single fixed threshold STILL fails across specimens
Even though carbides are *always* darker than the matrix in BSE, the **exact gray level** (0–255) changes from specimen to specimen and image to image because:
- The microscope operator adjusts detector brightness/contrast per session, and the matrix composition itself changes between `AsCast` and `Q980` (as Cr and C move into secondary carbides).
- The starter code stretches each image's 1st–99th percentiles to `[0, 1]` (`src/reliable_sem/core.py`). If an image contains pitch-black etched trenches (like `AsCast_Detail_Nital`), those trenches pin the 1st percentile near black, pushing the actual carbide gray values *up* into the middle of the `[0, 1]` range (mean 0.64!), right past a fixed cut-off learned on other specimens (0.45–0.55).

---

## 4. Dwell Time, Shot Noise, and the Cost Trade-off

**Dwell time** is how long the electron beam pauses on a single pixel before moving to the next [Goldstein et al., 2018].

- **Shot noise (Poisson noise):** Electrons arrive randomly like raindrops on a roof. If you count raindrops for only a tiny fraction of a second, your count fluctuates wildly from pixel to pixel (grainy/noisy image). If you wait longer, the random fluctuations average out, and the **Signal-to-Noise Ratio (SNR)** improves [Goldstein et al., 2018].
- **Exact dwell times in our dataset** (verified in `data/selection.csv` and `data/processed/index.json`):
  - **All 6 Nital low-dwell views** (`bse_low`, `se_low`): **0.3 µs** per pixel
  - **All 6 Vilella low-dwell views** (`bse_low`, `se_low`): **0.5 µs** per pixel
  - **All 12 high-dwell views** (`bse_high`, `se_high`): **10 µs** per pixel

> **Important discovery from `data/selection.csv`:** Every Nital low-dwell scan uses **0.3 µs** (a **33×** jump to 10 µs high dwell), while every Vilella low-dwell scan uses **0.5 µs** (a **20×** jump to 10 µs). That means Nital fast scans collect **40% fewer electrons per pixel** than Vilella fast scans—and you can visibly see heavier horizontal scan-line noise in the 0.3 µs Nital `bse_low` images!

- **Replay proxy cost** (`docs/evaluation.md`): Each view costs `dwell_µs × 1,024 × 1,024` pixels:
  - 0.3 µs low view = **314,572.8** cost units
  - 0.5 µs low view = **524,288.0** cost units
  - 10 µs high view = **10,485,760.0** cost units (so upgrading from low to high pays **both** low + high ≈ 10.8–11.0 million units—roughly **21× to 34×** more expensive than stopping at `bse_low`!).
  - **Limit to remember:** As `docs/challenge.md` warns, this is a replay proxy, *not* real microscope wall-clock time or calibrated physical electron dose.

---

## 5. Metallurgy of Our 3 HCCI Specimens (and What `Classes.txt` Reveals)

High-chromium cast iron (HCCI; 26 wt.% Cr in this dataset [Bachmann et al., 2026]) acts like a natural metal-matrix composite: very hard **eutectic $M_7C_3$ carbides** resist abrasive wear, while the surrounding **metallic matrix** supports them [Pourasiabi & Gates, 2022].

Our dataset contains **3 specimen heat-treatment states**, and checking the original 7-class labels (`data/raw/Classes.txt` + inspecting the raw masks in `data/raw/Masks/`) shows exactly how the microstructure evolves across them:

### Specimen 1: `AsCast` (As-cast — no heat treatment after solidification)
- **Phases in raw masks:** `EutecticCarbides_all` (Magenta), `FreshMartensite_AsCast` (Cyan), `Austenite_AsCast` (Blue).
- **Metallurgy:** When molten HCCI cools directly into a solid, eutectic $M_7C_3$ carbides grow and pull Cr and C out of the liquid immediately next to them [HCCI solidification literature].
  - Far from the carbides, the matrix stays packed with dissolved Cr and C, which pushes its martensite-start ($M_s$) temperature below room temperature—so it stays as **soft, smooth Austenite** (Blue).
  - Directly wrapping each eutectic carbide is a Cr/C-depleted halo where $M_s$ is higher—so that narrow rim transforms into **rough, etched Fresh Martensite** (Cyan) hugging every carbide!
- **Visual consequence for our algorithm:** In `AsCast`, the eutectic carbides are smooth, the fresh martensite rims right around them are rough/pitted, **and the bulk austenite patches further away are ALSO smooth**!

### Specimen 2: `Q980_0h_WC` (Heated to 980 °C, 0-hour hold, Water Cooled)
- **Phases in raw masks:**
  - Detail masks (`671_Mask.png`): `EutecticCarbides_all` (Magenta), `TemperedMartensite_Q980_pure` (Yellow), `SecondaryCarbides_Q980` (Green), `RetainedAustenite_Q980_0h` (Orange).
  - Overview masks (`665_Mask.png`): `EutecticCarbides_all` (Magenta), `TemperedMartensite_Q980_inclSecCarb` (Brown — secondary carbides are too small to outline individually at overview scale, so they are grouped into the matrix class), `RetainedAustenite_Q980_0h` (Orange).
- **Metallurgy:** Heating HCCI to **980 °C** is a **destabilization heat treatment** [HCCI heat-treatment literature]. Because the hold time is **0 hours** before **water quenching (WC)**, destabilization is only partial: some fine **secondary carbides** precipitate and much of the matrix transforms to **martensite**, but sizable smooth islands of **retained austenite** (`RetainedAustenite_Q980_0h`) remain untransformed.
- **Visual consequence for our algorithm:**
  1. The martensite + fine secondary carbide matrix is heavily speckled with dark micro-features in BSE, causing pure darkness thresholds (fitted & Otsu) to **massively over-predict** carbide % (+12 to +41 pp!).
  2. The leftover **retained austenite** patches (visible in `Q980_0h_WC_Overview_Nital` and `Vilella`) are **smooth and flat**—so a smoothness cue can mistake retained austenite for smooth eutectic carbide!

### Specimen 3: `Q980_9h_AC` (Heated to 980 °C, 9-hour hold, Air Cooled)
- **Phases in raw masks:**
  - Detail masks (`311_Mask.png`, `707_Mask.png`): `EutecticCarbides_all` (Magenta), `TemperedMartensite_Q980_pure` (Yellow), dense `SecondaryCarbides_Q980` (Green). **No retained austenite!**
  - Overview masks (`701_Mask.png`): `EutecticCarbides_all` (Magenta), `TemperedMartensite_Q980_inclSecCarb` (Brown).
- **Metallurgy:** Holding at **980 °C for 9 hours** lets abundant **secondary carbides** precipitate and coarsen throughout the matrix, stripping enough C and Cr out of the austenite to raise $M_s$ so that even slow **air cooling (AC)** converts virtually all of the matrix into **martensite** [HCCI destabilization literature].
- **Visual consequence for our algorithm:**
  - **CRITICAL DISTINCTION:** Our challenge target (`EutecticCarbides_all`) counts **ONLY the large eutectic carbides**—**NOT** the thousands of tiny precipitated **secondary carbides** (`SecondaryCarbides_Q980`)!
  - Because secondary carbides are chemically carbides too (and etch with dark borders in Vilella), pixel-by-pixel darkness thresholds count them and over-predict eutectic carbide % (e.g., Otsu predicts ~40–41% on `Q980_9h_AC_Detail_Vilella` when true eutectic carbide is only 19.3%).
  - **Why spatial smoothness works physically:** Eutectic carbides are **large, monolithic, smooth regions**, whereas secondary carbides are **tiny dispersed specks** that make the matrix look rough/textured at a ~10–20 pixel patch scale!

---

## 6. Chemical Etching: Nital vs. Vilella's Reagent

Before SEM imaging, polished metal surfaces are dipped in acid (**etching**) to reveal phase boundaries [ASM / metallography sources]:
- **Nital** (nitric acid in ethanol): mainly attacks the iron-rich metallic matrix (especially martensite) and grain boundaries while leaving Cr-rich $M_7C_3$ carbides largely unattacked.
- **Vilella's reagent** (picric acid + hydrochloric acid in ethanol): widely used on high-alloy steels and cast irons to cleanly reveal martensite, retained austenite, and fine carbide boundaries/precipitates.

**What we directly observed comparing Nital vs. Vilella on the SAME physical spots** (see `notes/02_region_observations.md`):
- In **AsCast**, both etchants leave carbides standing slightly raised with dark boundary grooves in BSE and glowing white halos in SE, though Vilella etches the `FreshMartensite_AsCast` rim around the carbides into sharper pitted relief (`AsCast_Detail_Vilella`).
- In **`Q980_9h_AC`**, Vilella etches much stronger, higher-contrast topographic relief around the matrix and fine secondary carbides (`Q980_9h_AC_Detail_Vilella`, `Overview_Vilella`), whereas Nital leaves the matrix paler and flatter (`Q980_9h_AC_Detail_Nital`, `Overview_Nital`).

---

## 7. Three Real SEM Artifacts Caught in Our 12 Regions

Inspecting all 48 views revealed **three textbook SEM artifacts** that directly affect automated measurements:

### Artifact 1: Carbon Contamination Rectangles ("Scan Boxes")
- **Where seen:** Very strong in `AsCast_Overview_Vilella` (`se_low`/`se_high`, bottom-right), `Q980_9h_AC_Detail_Nital` (`se_low`/`se_high`, lower-left), `Q980_9h_AC_Overview_Nital` (`se_high`, center/lower-center), plus a faint band in `AsCast_Detail_Nital` (`se_high`).
- **Physics:** When an SEM scans a smaller box (for focusing or a prior detail shot), the electron beam cracks trace hydrocarbon molecules in the vacuum chamber and deposits a nanometer-thin dark rectangular film of amorphous carbon [Goldstein et al., 2018; Rave Scientific].
- **Why SE sees it and BSE mostly doesn't:** Because SE escapes only from the top ~1–10 nm, a thin surface carbon film drastically lowers SE emission (making a dark box). High-energy 10 kV BSE electrons punch right through the thin carbon layer into the metal below, so the box is nearly invisible in BSE!
- **Lesson for our project:** A strong physics reason to trust **BSE** over **SE** for measuring carbide fraction.

### Artifact 2: Likely Non-Conductive Surface Debris / Charging Spots
- **Where seen:** Large dark-in-BSE / bright-in-SE spots in `Q980_0h_WC_Detail_Nital` (two blobs in the matrix/carbide edge) and `Q980_9h_AC_Detail_Nital` (one large oval spot within the upper-right carbide), plus smaller spots in `Q980_0h_WC_Overview_Nital` and `Q980_9h_AC_Overview_Nital`.
- **Why they appear to be removable surface contaminants (hypothesis, not chemically confirmed):** In `Q980_0h_WC_Detail`, `Q980_0h_WC_Overview`, and `Q980_9h_AC_Overview`, the Nital and Vilella images show the **exact same physical carbide grains**, and those dark-BSE / bright-SE spots are **absent** in the Vilella scans—suggesting temporary surface debris removed during re-polishing/re-etching rather than bulk microstructural features. Two caveats keep this a hypothesis rather than proof: (1) without chemical microanalysis (e.g., EDS), their exact composition cannot be confirmed; and (2) in `Q980_9h_AC_Detail_Nital`, the cropped window does not overlap Vilella at that exact spot, and the reference mask includes that spot inside the carbide region (while excluding the isolated matrix spot in `Q980_0h_WC_Detail_Nital`).
- **Physics [Goldstein et al., 2018]:** Low-atomic-number ($Z$) insulating surface contaminants (such as dust/organic/oxide specks) yield very low BSE signal (**dark in BSE**) while accumulating negative surface charge and protruding topographically, which boosts secondary-electron emission (**bright white in SE**). By contrast, a true physical cavity/pit traps electrons in *both* channels and stays **dark in both BSE and SE** (e.g., tiny boundary pits in `Q980_9h_AC_Detail_Nital`).
- **Lesson for our project (SE as a second opinion):** Comparing BSE and SE can flag "very dark in BSE + very bright in SE" pixels as candidate charging/surface-contaminant artifacts rather than bulk carbide or pores—though their area impact is small (~1–2%) unless they distort a global threshold, and reference-mask treatment of these spots is inconsistent across regions.

### Artifact 3: Etched Boundary Trenches & SE Edge Halos
- **Where seen:** Most dramatic in `AsCast_Detail_Nital` and `AsCast_Detail_Vilella` (thick pitch-black outlines in BSE; glowing white rims in SE).
- **Physics:** Chemical etching dissolves the softer matrix/depleted boundary faster than the inert $M_7C_3$ carbide, carving a narrow step/groove around every carbide. In SE, electrons escape easily from the steep edge (**bright white edge effect** [Goldstein et al., 2018]). In BSE, electrons scattered inside the deep narrow groove get blocked by the groove walls (**topographic shadowing → pitch-black outline**).
- **Why this broke starter Otsu by 51.1 pp on `AsCast_Detail_Nital`:** The pitch-black outlines (~11% of pixels) are *far* darker than both the medium-gray carbides (62%) and the bright matrix (27%). Otsu puts its threshold between "black outlines (11%)" and "everything else (89%)" instead of between carbides and matrix!

---

## 8. Inside `Metadata_All_Samples.xlsx` and the Full 774-Image HCCI Dataset

Inspecting `Metadata_All_Samples.xlsx` (present in both `data/raw/` and the full extracted `HCCI Dataset` archive) reveals exact acquisition parameters that are **not** shown in `index.json`—including two major details directly relevant to designing our method:

### A. Exact parameters of our 48-image starter subset (`Helios NanoLab`, 10 kV)
- **Beam current:** **1.375 nA** (`1.375e-9 A`) across all 48 selected images.
- **Magnification & native pixel size (`Overview` vs. `Detail`):**
  - **Overview:** **600×** magnification, native pixel size **104.2 nm/pixel** (`1.04167e-7 m`).
  - **Detail:** **3,250×** magnification, native pixel size **19.2 nm/pixel** (`1.92308e-8 m`; `1.91956e-8 m` on `Q980_0h_WC_Detail_Nital`).
  - **Scale ratio = ~5.4×!** *(Caveat from `data/README.md`: registered crops are not guaranteed to preserve exact physical calibration, so do not claim exact µm measurements—only the ~5.4× relative scale jump.)*
  - **Why this matters for our algorithm:** A fixed pixel patch size (such as a 15-pixel smoothness window) covers **~5.4× more real metal** in an `Overview` image than in a `Detail` image! In `Overview`, eutectic carbide fingers can be only ~20–40 px wide, so a large window overlaps boundaries much more often than in `Detail` (where carbides are hundreds of pixels wide).
- **Working Distance (WD) & session split between Vilella and Nital:**
  - All 6 **Vilella** regions: **WD ≈ 6.03–6.29 mm**, low dwell **0.5 µs**.
  - All 6 **Nital** regions: **WD ≈ 7.90–8.01 mm** (~2 mm farther from the lens!), low dwell **0.3 µs**.
  - That confirms Nital and Vilella were acquired in separate microscope sessions with different working distances and fast-scan dwell times—not just different acid etchants!

### B. What else exists in the full HCCI dataset (all 4 microscopes, 3 voltages, 3+ detectors)
The full dataset (`777` rows in `Metadata_All_Samples.xlsx`; `780` image files / `776` mask files in the extracted folder) images the **exact same 3 specimens** (`AsCast`, `Q980_0h_WC`, `Q980_9h_AC`) across 4 SEMs:

| Microscope (`SEM`) | Electron Gun | Voltages | Detectors | Overview / Detail Mag* | Native Pixel Size (Overview / Detail) | Dwell (low / high) |
|---|---|---|---|---|---|---|
| **Helios NanoLab** *(starter = 10 kV SE/BSE)* | FEG | 5, 10, 20 kV | SE, BSE, InLens | 600× / 3,250× | 104.2 nm / 19.2 nm | 0.3 µs (Nital) or 0.5 µs (Vilella) / 10 µs |
| **Helios G4 PFIB CXe** | FEG | 5, 10, 20 kV | SE, BSE, InLens | 1,000× / 5,000× | 67.4 nm / 13.5 nm | 0.5 µs / 10 µs |
| **VEGA3 XMH** | **W** (Tungsten) | 5, 10, 20 kV | SE, BSE | 4,000× / 20,000× | 68.6 nm / 13.7 nm | 0.32 µs / 10 µs |
| **Zeiss Gemini** | FEG | 5, 10, 20 kV | SE, BSE, InLens (and ABS) | 500× / 2,800× | 74.4 nm / 13.3 nm | ~1.67 µs / ~12.9 µs |

*\*Microscope brands define nominal magnification against different display-width conventions, which is why VEGA3 XMH reports 4,000×/20,000× even though its actual pixel size (68.6 / 13.7 nm) matches Helios G4 PFIB CXe (67.4 / 13.5 nm)!*

### C. Visual lesson from the extra full-dataset views (`AsCast_Detail_Nital`)
Inspecting extra images of the exact same `AsCast_Detail_Nital` carbide grain from the full dataset illustrates two classic SEM principles [Goldstein et al., 2018]:
- **Accelerating voltage (5 kV `623.png` vs. 20 kV `647.png`, both BSE high):** Higher voltage sends electrons much deeper and wider inside the iron (**larger interaction volume**). As a result, `623.png` (5 kV) has razor-sharp edges and crisp fine matrix pits, whereas `647.png` (20 kV) looks visibly softer/blurred at phase boundaries and matrix micro-features!
- **InLens detector (`637.png`, 10 kV high):** Mounted inside the electron column, InLens captures ultra-surface-sensitive SE1 electrons, giving a 3D embossed/bas-relief look where carbide and matrix share almost the same mean gray level—great for seeing surface steps, poor for brightness thresholding.
- **Cross-microscope check (`743.png`, Zeiss Gemini 10 kV BSE high):** Same carbide grain, sharper matrix texture at 6.1 mm WD, yet the exact same dark etched boundary trenches persist.

### D. Practical advice for our hackathon scope
- **There are still only 3 specimens in the entire 774-image archive**, so pulling more images does **not** add new metal samples—it only adds more microscope/voltage/detector views of the same 3 specimens.
- **Stay on the official 48-image subset first** so all results remain directly comparable to [docs/baseline-results.md](../docs/baseline-results.md) and [docs/evaluation.md](../docs/evaluation.md).
- **Optional Thursday bonus idea** (listed in [docs/challenge.md](../docs/challenge.md)): once our method works cleanly on Helios NanoLab 10 kV, testing whether our *already-trained* method (without retuning!) still measures reliably—or properly **abstains**—on a different microscope (like the tungsten `VEGA3 XMH` or `Zeiss Gemini`) or different voltage (`5 kV` / `20 kV`) would make a killer bonus robustness test!

---

## 9. Key Takeaways & Testable Hypotheses for Building Our Method

1. **Measure on BSE, not SE:** BSE directly measures atomic-number ($Z$) contrast and ignores thin surface carbon boxes; SE contrast between carbide and matrix is weak, unstable, and heavily distorted by edge halos and carbon rectangles.
2. **Darkness + Smoothness has a real physical meaning:**
   - **Darkness (BSE)** separates lower-$\bar{Z}$ Cr-carbides from the higher-$\bar{Z}$ Fe-matrix.
   - **Smoothness (spatial homogeneity)** separates **large monolithic eutectic carbides** from **fine secondary carbides and etched martensite** in the matrix—and blurring before thresholding suppresses the thin black boundary trenches that fooled Otsu on `AsCast_Detail_Nital`!
3. **Why Smoothness alone isn't perfect (two confirmed metallurgical traps):**
   - Smooth **as-cast austenite** (`AsCast_Detail_Vilella` upper-left) and smooth **retained austenite** (`Q980_0h_WC_Overview_Nital` lower-left/right) are *also* smooth—explaining the exact two largest misses (10.6 pp and 13.0 pp) in Alexander's exploratory slow-BSE test!
4. **Why fast-BSE (`bse_low`) can fail and when to request `bse_high` (Hypothesis to test):**
   - All 4 regions where fast-BSE smoothness pointed the wrong way in `DECISIONS.md` (`AsCast_*_Nital`, `Q980_9h_AC_*_Nital`) are **0.3 µs Nital** scans (40% shorter dwell than Vilella's 0.5 µs, with strong horizontal scan-line noise and paler Nital matrix relief).
   - **Hypothesis to test in code:** Can we estimate noise level / dwell reliability directly from `bse_low` (or disagreement between two simple fast estimates, e.g. blurred-darkness vs. unblurred/Otsu or sensitivity to blur radius) to decide **when `bse_low` is untrustworthy and paying for `bse_high` is worth it**?

---

## 10. Sources & Citations

1. **Dataset:** B.-I. Bachmann, M. Stiefel, M. Müller, and F. T. Mücklich, *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*, Zenodo v1, DOI [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379) (CC BY 4.0). Also documented in repo `data/README.md` and `data/raw/Classes.txt`.
2. **SEM Physics (SE, BSE, $Z$-contrast, Castaing's weight-fraction rule, edge effect, dwell time & SNR):** J. I. Goldstein, D. E. Newbury, J. R. Michael, N. W. M. Ritchie, J. H. J. Scott, and D. C. Joy, *Scanning Electron Microscopy and X-Ray Microanalysis*, 4th ed., Springer (2018), Ch. 2 & Ch. 6.
3. **HCCI Carbide Fraction & Abrasive Wear:** H. Pourasiabi and J. D. Gates, *Effects of chromium carbide volume fraction on high-stress abrasion performance of NbC-bearing high chromium white cast irons*, *Wear*, vols. 498–499, 204312 (2022), DOI [10.1016/j.wear.2022.204312](https://doi.org/10.1016/j.wear.2022.204312) (cited in `README.md`).
4. **HCCI Metallurgy (Solidification, Cr/C-depleted martensite rims, destabilization at ~980 °C, secondary carbide precipitation, air vs. water cooling) & Etching (Nital vs. Vilella's reagent):** Standard physical metallurgy & metallography literature (ASM International / metallographic etchant references; HCCI destabilization studies indexed via ScienceDirect / MDPI / NIH).
5. **SEM Carbon Contamination Rectangles:** Goldstein et al. (2018) and SEM contamination technical guides (e.g., Rave Scientific / GlobalSino).
