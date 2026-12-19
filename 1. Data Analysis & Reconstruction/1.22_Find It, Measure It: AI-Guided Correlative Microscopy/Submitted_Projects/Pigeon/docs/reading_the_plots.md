# How to read the plots

This guide belongs to [Results](results.md): it explains, in plain language, the brass figures shown there.

Each field processed by `run_afm.py` produces up to nine figures, `01_level.png` … `09_registration_landmarks.png`. This page explains every figure in plain language:

- **what question it answers**;
- **what you are looking at**;
- **how to read it**, step by step;
- **what the brass run shows**;
- **what good and bad look like**;
- **what it cannot tell you**.

All brass numbers come from the committed run in `AFM_test/afm_out_pipeline/brass/` (CSV files and `REPORT.md`). Other fields produce the same figures. The 700 µm wire survey produces only the decision map, because it has no AFM.

> **Three ideas you need for every plot**
>
> 1. **Noise floor.** Every AFM scan has random jitter. We measure it by comparing the trace and retrace scans of the same lines (brass: **5.24 nm**). A "feature" only counts if it is clearly bigger than that.
> 2. **Two instruments, one map.** The SEM (SE, BSD, EDS) and the AFM are different instruments. To compare them, the AFM image must be laid on top of the SEM image in exactly the right place, like aligning two transparencies. This is called **registration**, and on these datasets it is **provisional**, not verified.
> 3. **Relative, not certified.** Heights from BSD are comparative estimates and EDS values are relative signals. Only the AFM is a direct height measurement, and even its absolute calibration is not certified here.

> **Which plots depend on registration?**
>
> **Registration-independent (AFM only):** 01, 02, 06, 08. They stay valid even if the alignment is wrong.
>
> **Registration-dependent (AFM combined with SEM):** 03, 04, 05, 07, 09. If the registration flag in `REPORT.md` is *OFFSET* or *UNVERIFIED*, read these with care.

---

## 01 · Levelling: "What does the surface look like once the tilt is removed?"

![01_level](../Figures/01_level.png)

*Left: raw AFM height. Middle: the fitted background (tilt). Right: the levelled height used by every later step.*

**Why this plot exists.** A sample is never mounted perfectly flat. A tilt of a fraction of a degree, over 24 µm, adds hundreds of nanometres of fake slope, far more than the features we care about. Before anything else, that tilt has to be removed.

**What you are looking at.**
- **Left, raw:** the height exactly as recorded. On brass the colour runs from about 4.0 µm (left, yellow) to about 3.3 µm (right, blue). That change is almost entirely tilt; the real features are barely visible.
- **Middle, fitted background:** a smooth tilted plane fitted to the surface. The fit ignores outliers (iterative clipping), so the deep pit does not pull it off.
- **Right, levelled:** raw minus background. The colour scale drops to about ±0.1 µm and the real surface appears: the inclusion pit (dark, top centre), long straight polishing scratches, and small bright particles.

**How to read it.**
1. Check the middle panel is **smooth and featureless**. If you can see the pit or scratches in it, the fit is absorbing real topography.
2. Check the right panel is **flat on average**: mostly one colour, with features standing out. A leftover gradient from one side to the other means the levelling order is too low.
3. Note the **cropped band at the top**: the first rows of a scan are often distorted while the scanner settles. On brass, 40 rows are removed (`crop_top_px=40`).

**Good vs bad.** Good: a featureless background and a flat levelled map. Bad: a "ghost" of the pit in the background panel, or a bowl or saddle shape left in the levelled map.

**What it cannot tell you.** Absolute height. Levelling deliberately throws away the overall tilt and offset, so all later heights are *relative to the local surface*.

---

## 02 · Feature maps: "Where is the surface doing something interesting?"

![02_feature_maps](../Figures/02_feature_maps.png)

*Four views of the levelled scan: height, gradient (steepness), local standard deviation (local roughness) and entropy (local texture).*

**Why this plot exists.** "Interesting" can mean several things: a deep hole, a steep edge, a rough patch or a complicated texture. Each panel is a different detector for one of these.

**What you are looking at.**

| Panel | Plain meaning | Bright means | Brass example |
|---|---|---|---|
| **height** | The levelled surface (same as 01, right) | High (yellow) or low (dark) | The pit is dark; the particles are small bright dots |
| **gradient** | How steep the surface is at each point | Steep walls and edges | A bright crescent on the pit rim; small rings around particles |
| **local_std** | How much the height varies in a small window (15 px ≈ 0.7 µm) | Bumpy neighbourhoods | Again the pit rim; nearly everything else is dark (smooth) |
| **entropy** | How "complicated" the local pattern is (disk of 7 px) | Textured areas, even if shallow | The pit, **and the whole scratch network** |

**How to read it.**
1. Features that are bright in **gradient and local_std** are strong, physical relief: edges, pits and particles. These drive feature detection.
2. Features bright **only in entropy** are textured but shallow, such as scratches. Entropy catches them, but they may not be scientifically interesting.
3. A feature that appears in **all four** panels (here the pit) is the most robust detection.

**What the brass run shows.** The pipeline finds 23 AFM features. The dominant one is the inclusion pit, and the rest are particles and scratch intersections.

**What it cannot tell you.** Whether a feature is *chemically* different: AFM sees only shape. Also, entropy responds to scan artefacts such as line noise, so **high entropy means "texture", not "important"**.

---

## 03 · Alignment: "Where does the AFM scan sit on the SEM image?"

![03_alignment](../Figures/03_alignment.png)

*Left: SEM secondary-electron image (the reference map). Middle: the AFM height overlaid on it. Right: the BSD-derived height of the same area. Axes are SEM coordinates in µm.*

**Why this plot exists.** Every combined result (is this feature chemical or shape?, does BSD predict AFM height?) assumes the AFM is placed on the right spot of the SEM image. This plot lets you **see** that placement.

**What you are looking at.**
- **Left:** the SEM image, the large map everything is drawn on. The inclusion is the dark elongated feature with a bright rim near (528, −260).
- **Middle:** the same SEM image with the AFM laid on top in colour. The coloured square is the **AFM footprint**, i.e. where AFM data exist.
- **Right:** height estimated from the backscatter detectors, as an independent view of the same relief.

**How to read it.**
1. **Compare landmarks across the boundary.** Follow the pit or a scratch from the grey SEM into the coloured AFM. If they continue smoothly, the placement is good. If they jump or are doubled, the AFM is shifted.
2. **Look at the footprint.** Anything outside the coloured square has **no AFM data**, and no height claim can be made there.

**What the brass run shows.**
- The AFM pit sits **slightly left of and below** the SEM inclusion. The registration check measures this (see plot 09 and the *OFFSET* flag in `REPORT.md`).
- The AFM footprint covers only the **lower-left part** of the SEM view, and the inclusion lies at its **top edge**. This is why some brass targets have insufficient AFM coverage.

**What it cannot tell you.** How large the misplacement is, precisely. Your eye detects about 1 µm shifts only on sharp features. Plot 09 quantifies it.

---

## 04 · AFM vs reference height: "Do two height measurements agree, and where don't they?"

![04_afm_minus_reference](../Figures/04_afm_minus_reference.png)

*Left: AFM relief. Middle: BSD-derived relief (reference). Right: AFM minus reference. Same colour scale, in µm.*

**Why this plot exists.** We have two independent views of the same height. Where they agree, we can trust both. Where they disagree, the **shape of the disagreement** says why.

**What you are looking at.**
- **Left and middle:** the two height maps on the same colour scale (blue = low, red = high, white = average).
- **Right:** the difference. White means the two agree; orange or purple means one is higher than the other.

**How to read the difference map: the "edge test".**
- **Uniform colour over a whole feature:** the depths disagree, i.e. one method under- or overestimates height.
- **A pair of opposite colours on opposite edges of a feature** (orange on one side, purple on the other): the classic sign of **misplacement**. If one map is shifted, one edge gets "AFM higher" and the opposite edge "AFM lower".
- **Noise-like speckle everywhere:** normal, from noise and resolution differences.

**What the brass run shows.** Both maps clearly see the pit, but the difference map shows a **bipolar orange/purple pair along the pit edges**, consistent with a residual shift. The numbers confirm that agreement depends strongly on placement (`registration_comparison.csv`):

| Placement | Pearson r | RMSE (nm) |
|---|---|---|
| Default (package feature-anchored) | 0.50 | 42.2 |
| Default + ECC refinement | 0.31 | 51.0 |
| Saved + check offset (*reported, not applied*) | 0.90 | 19.1 |

> **Warning**
>
> Do **not** pick the placement with the best numbers. The offset was found with the same SEM-side channels this comparison uses, so a better r is expected and is not independent proof. Neither placement is independently validated.

**What it cannot tell you.** Which map is "right". The reference here is itself an estimate, not a certified height standard.

---

## 05 · Decision map: "What is each feature, and what should I measure next?" (main output)

![05_decision_map](../Figures/05_decision_map.png)

*Every candidate drawn as a circle on the SEM image. Colour = conclusion, number = priority rank, yellow lines = AFM field.*

**Why this plot exists.** It is the **operator's summary**: one picture combining AFM relief, BSD composition and EDS chemistry into a conclusion and a recommended next step per feature.

**What you are looking at.** Each circle is a candidate region (its size is the feature size). The colour is the conclusion:

| Colour | Conclusion | What it means | Typical next step |
|---|---|---|---|
| 🔴 red | **mixed** | Relief above noise **and** material contrast | Finer AFM + slower EDS (highest priority) |
| 🔵 blue | **composition** | Material contrast, but flat | Slower EDS |
| 🟢 green | **shape** | Relief, but no material contrast | Finer AFM |
| ⚪ grey | **flat or hidden** | Neither is detectable | Check AFM phase, or skip |
| 🟣 purple | **not enough data** | No AFM coverage there | A new AFM scan |
| 🟠 orange | **outside SEM/BSD field** | No SEM-side data | Not assessable |

"Relief" means the feature's height range (95th − 5th percentile) exceeds **6 × the noise floor**.

**How to read it.**
1. Start with the **numbered** circles: they are the priority ranking.
2. Look at the **yellow lines**. Purple circles are always outside them: the pipeline is telling you "I'd need AFM here" instead of guessing.
3. Large red circles mark features with both shape and chemistry, the most informative targets.

**What the brass run shows.**
- **38 candidates:** composition 11, shape 10, flat 7, not enough data 6, mixed 3, outside the field 1.
- The two big red circles cover the **inclusion**.
- The purple circles sit above the AFM field, which is direct visual evidence for the coverage gap.
- Stability: the decisions were recomputed over **27 runs** with thresholds scaled ×0.8, ×1.0 and ×1.2 and each alternative registration. **18 candidates were stable and 12 uncertain.**

**What it cannot tell you.** That a label is *true*. The labels are rules applied to provisional, relative data. Material contrast is relative signal, not calibrated concentration, and every label near the inclusion depends on registration (see 09).

---

## 06 · Information tiles: "Where would a finer AFM scan add the most?"

![06_entropy_tiles](../Figures/06_entropy_tiles.png)

*Left: levelled AFM with the top-5 tiles numbered. Right: the scan cut into tiles, coloured by "excess entropy" (bits above noise).*

**Why this plot exists.** AFM time is expensive. A rescan at higher resolution is only worth it where the surface carries **more detail than noise**.

**What you are looking at.** The scan is cut into 64 × 64 pixel tiles (about 3 µm). For each tile we measure:
- how complicated the height pattern is (entropy, in bits);
- how complicated **pure noise** would look in the same tile, using the noise image.

The colour is the **difference**: the information that cannot be explained by noise.
- Black or dark purple: the tile looks like noise, so a rescan would add little.
- Orange or yellow: real structure, a good place to zoom.

**How to read it.**
1. The numbered tiles (1 = best) are the recommended zoom locations.
2. Compare with the left panel to see *what* each tile contains.
3. Count the bright tiles: a few means "focus"; many means "the whole field is textured".

**What the brass run shows.**
- Tile 1 (+4.4 bits, rms 77 nm) and tiles 2–3 sit **on the pit**. Tile 4 is a particle at the top right, and tile 5 a particle cluster.
- Only **8 tiles** exceed 1 bit, so most of the brass field is smooth and not worth rescanning.

**What it cannot tell you.** Scientific interest. A scratch can carry lots of information but be irrelevant. The tiles also use AFM only, with no chemistry.

---

## 07 · Height from the four BSD quadrants (Task 2): "Can the fast detector predict the slow measurement?"

![07_bsd_geometry](../Figures/07_bsd_geometry.png)

*Left: height predicted from the four backscatter quadrants (red = high, blue = low), black outline = AFM field, purple circles = "not enough data" candidates. Right: BSD-predicted vs AFM height, one dot per pixel.*

**Why this plot exists.** The SEM's backscatter detector has four segments arranged around the beam, like **four lamps around an object**. A slope facing a segment looks brighter in it. Comparing the four images gives the tilt of the surface at each pixel, and adding up the tilts gives a height map in seconds. If this matched AFM, many slow AFM scans could be skipped.

**How the prediction is made, in four steps.**
1. Differences between opposite quadrants give slopes in x and y.
2. The slopes are smoothed and integrated into a height shape.
3. The scale (gain) of that shape is fitted to the AFM.
4. To test it honestly, the fit is made on **one half** of the AFM field and scored on the **other half** ("held-out"). The title shows both halves: **r = 0.54 / 0.72** (1.0 would be perfect).

**Left panel: the predicted map.**
- The **blue blob** is the pit, in the right place and with the right shape.
- The **red stripe** along its lower-right edge is a predicted hill that the AFM does not show.

**Right panel: the honesty test.** Each dot is one pixel. The x-axis is what BSD predicted and the y-axis is what AFM measured. A perfect prediction puts every dot on the **red 1:1 diagonal**.

| What you see | What it means |
|---|---|
| A dense cluster at (0, 0) | Flat areas: both agree there is nothing there |
| Pit pixels reach about **−400 nm** in AFM but only about **−120 nm** in BSD | **Compression:** BSD sees the hole but thinks it is about 3× shallower |
| A **vertical arm** (BSD ≈ 0, AFM deep) | Pixels where AFM sees the pit and BSD sees flat surface |
| A **horizontal arm** (AFM ≈ 0, BSD negative) | Pixels where BSD sees the pit and AFM sees flat surface |

**Interpreting the arms: misalignment or model?** The two arms are the typical signature of **two maps slightly shifted** relative to each other: the pits overlap only partly. Misalignment cannot explain all of it, though. Even the deepest pixels, which are inside the pit in both maps, stay compressed. Likely model reasons:
- integrating slopes loses broad, deep shape;
- steep walls give poor BSD signal;
- the gain is fitted mostly on flat pixels;
- brass phases also change BSD brightness through composition.

The two causes cannot be separated until the registration is independently verified.

**Honest reading.** BSD gives a good **qualitative** relief prior (where the holes and bumps are), but **not quantitative height or roughness**.

| Field | Held-out r | Reading |
|---|---|---|
| Brass | 0.54 / 0.72 | Some spatial correspondence; absolute scale unreliable |
| Polymer fine | see `REPORT.md` (preliminary) | No meaningful held-out correlation |
| Polymer broad | −0.04 / −0.11 | No positive reconstruction |
| Wire | not evaluated | No four-quadrant BSD |

> **Warning**
>
> The scatter plot uses **all overlapping pixels** (fit and test halves together), not held-out pixels only. Quote the held-out r from the title, not an impression of the scatter.

---

## 08 · Top-feature profile: "How big is the main feature, in numbers?"

![08_top_feature_profile](../Figures/08_top_feature_profile.png)

*Left: levelled AFM with two profile lines through the strongest feature (red = across, cyan = along). Right: height along each line.*

**Why this plot exists.** Colour maps are hard to quantify. A profile is like **cutting a cake and looking at the side**: it turns the strongest feature into numbers anyone can check (depth, width and wall shape).

**What you are looking at.**
- **Left:** the levelled AFM. The dashed white line marks the **cropped top rows**; the red and cyan lines cross at the deepest point.
- **Right:** height (nm) against distance (µm) along each line, with 0 µm at the deepest point.

**How to read it.**
1. The **lowest point** is the depth: **486 nm** on brass.
2. The **width at half depth** is the standard size measure: **2.81 µm**.
3. **Compare the two curves.** Different shapes mean the feature is not round. On brass, one wall drops steeply (less than 1 µm) and the other rises slowly over about 6 µm, so the pit is **lopsided and elongated**.
4. **Check the edges.** If a curve stops abruptly or starts already low, the feature runs off the scan.

**What the brass run shows.** The pit is about half a micrometre deep, elongated and asymmetric, and it **touches the top edge of the scan** (the cropped band). Part of the pit was not captured, so a new AFM scan centred on it would characterise it fully.

**What it cannot tell you.** Roughness, or why the pit exists. It is one profile through one feature.

---

## 09 · Registration landmarks: "How far off might the AFM placement be?"

![09_registration_landmarks](../Figures/09_registration_landmarks.png)

*Left: SEM with arrows showing the leftover shift at each landmark (arrows ×5). Right: the same shifts as dots; (0, 0) = perfect.*

**Why this plot exists.** Most pipelines silently assume their alignment is correct. This plot **measures** how wrong it might be. Small, distinct details (scratch crossings, particles) called **landmarks** are found in both the AFM and the SEM-side map. Then, for each one, we ask: *how far is it from where the registration says it should be?*

**What you are looking at.** Three colours show three ways of placing the AFM:
- 🔵 **registration:** the default placement (the vendor package's feature-anchored transform);
- 🔴 **registration + ECC:** the default plus an automatic image-based refinement;
- 🟢 **saved + check offset (not applied):** the placement implied by the independent registration check.

**Left panel:** each arrow starts at a landmark and points to where it matched, **magnified ×5**. Long arrows all pointing the same way mean the **whole image is shifted** (a systematic error), not random noise.

**Right panel:** each dot is one landmark's leftover shift (dx, dy) in µm. The crossing of the grey lines, (0, 0), is perfect alignment.
- A **tight cluster far from (0, 0)** means a consistent shift.
- A **wide cloud around (0, 0)** means random error with no systematic shift.

**What the brass run shows** (median of 12 landmarks, `registration_landmarks.csv`):

| Placement | median dx (µm) | median dy (µm) | Reading |
|---|---|---|---|
| 🔵 registration | +1.84 | −0.80 | Clearly shifted |
| 🔴 registration + ECC | +2.43 | −0.70 | Refinement made it worse |
| 🟢 saved + check offset | +0.24 | −0.60 | Closer in x, still off in y |

**None of the three placements puts the dots on (0, 0).** The AFM position is uncertain at the **~1–2 µm level**.

**Why this matters.** Brass ROIs are only a few µm across. Shift the AFM by 1–2 µm and the same ROI covers a different patch of surface, so its height verdict can change. This is exactly why brass target 3's relief result changes between the two provisional placements, and why the joint chemistry-and-relief result is **reported as unresolved, not as a hit**.

> **Warning**
>
> The landmarks are matched against the same kind of SEM-side data used to find the offset. They show **consistency**, not independent validation. Settling the registration needs independent evidence, e.g. fiducial markers. Do not choose a placement because its residuals look smaller.

---

## Putting it together (brass)

| Question | Plot(s) | Short answer |
|---|---|---|
| Is the AFM data clean? | 01 | Yes, after removing the tilt; noise 5.24 nm |
| What features exist? | 02, 08 | A 486 nm deep, 2.8 µm wide pit, plus particles and scratches |
| Where is the AFM on the SEM? | 03, 09 | Approximately; a systematic ~1–2 µm uncertainty is **unresolved** |
| Do the height measurements agree? | 04, 07 | Same features; BSD depth compressed; edge patterns consistent with misplacement |
| What is each feature, and what next? | 05 | 38 labelled candidates; 6 need AFM that does not exist |
| Where should we zoom? | 05, 06 | On and around the pit; new AFM above the current field |

## Words to use and avoid

| Use | Avoid |
|---|---|
| relative relief, coarse AFM height range | roughness measured |
| provisional registration | verified alignment |
| qualitative BSD height prior | BSD replaces AFM |
| relative EDS signal | Cu concentration |
| candidate, proposal, follow-up | confirmed discovery |
