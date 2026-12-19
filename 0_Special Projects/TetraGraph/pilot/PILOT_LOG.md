# Pilot 61 papers → KG: step-by-step run log

- Started: 2026-12-08
- Purpose of this file: for each step, record **the task → candidates tried → result numbers → what was chosen and why**. Update it right after finishing each step.
- Source of the plan: artifact "DTMicroscope data input/output" → tab 2 → pilot plan.

## Terms

| Term | Meaning |
|---|---|
| Panel | One small image cell inside a figure. Example: (a), (b) of Fig. 6 |
| Scale bar | The length bar in a corner of an SEM image. It carries text such as "10 µm" |
| Length per px | How many µm one pixel of the image really is. Scale bar length ÷ number of pixels of the scale bar |
| VLM | A model that looks at an image and answers in text (vision-language model) |
| OCR | A tool that reads text in an image |
| Gold set | A sample that a person (here, Claude looking at the images directly) labeled, used to score candidates |
| Sheet | The paper list table shared with Zaki. Copy at `../00.paper.md` |

## Folders

| Path | Contents |
|---|---|
| `../paper/` | 61 paper PDFs (+1 duplicate) |
| `../figure/<paper>/` | 753 extracted figures, 251 tables |
| `scripts/` | Per-step scripts |
| `data/` | Per-step result tables (CSV, JSON) |
| `eval/` | Gold sets and per-candidate scoring results |
| `docker/Dockerfile` | Runtime environment `micro-pilot:1` |

## Runtime environment and available tools

| Tool | Status | Notes |
|---|---|---|
| Container `micro-pilot:1` | Built | PyMuPDF, OpenCV, scikit-image, Tesseract, RapidOCR, EasyOCR, open_clip, PyTorch(CPU) |
| Local VLM server `micro-vlm-yerim` | Running (GPU 0, port 8431) | Qwen2.5-VL-7B-Instruct, vLLM |
| Claude (this session and helper agents) | Available | Can look at images directly. No API key |
| GPU | 8 × A40 | GPUs 6 and 7 kept free (user instruction) |

---

## Overall progress

| Step | Scope | Status | Key numbers |
|---|---|---|---|
| 0 Inventory | 61 papers | Done | 1,004 items. 0 items with empty captions |
| 1 Figure classification | 61 papers | Done | 165 figures contain SEM (SEM only 112, SEM + other 53). Found in 59 papers |
| 2 Panels · scale bars | 61 papers | Done (hold items remain) | 851 SEM panels. 720 with confirmed position (142/165 figures). Length per px confirmed 302, caution 66 (after fixing with bar rule B7) |
| 3 Experiment table | 10 papers | Done | 148 samples, 130 series, 155 panels. 151 panels linked to a sample, 2 panels not linked (gold set basis) |
| 4 Measurement | 10 papers | Done (2nd improvement) | 155 panels: pass 95, caution 50, hold 10 (SAM + threshold combination). Fiber diameter within 0.5–2× of author value for 22/24 |
| 5 Author values | 10 papers | Done | 771 items (172 numbers, 506 observations, 93 claims). 48 numbers (28%) not linked to a sample |
| 6 Linking | 10 papers | Done (2nd improvement) | 19 series: agree 4, disagree 1, our trend unclear 9, not stated by authors 5 (1st round: 6, 4, 4, 5) |
| 7 Evaluation | 10 papers | Done | 52 questions. Answers supported by evidence: full KG 31–33, caption-only KG 11 (Qwen-32B) |

---

## Step 0. Inventory

**Task**: Put ID, paper, field, number, caption, page, and file for every figure and table in one table. Count items with missing captions.

**Method (no candidate comparison; this only merges existing data)**
- 43 PMC papers: use the XML info (number, caption) saved when downloading figures. Page numbers are filled by searching the PDF for the first 45 characters of the caption.
- 18 Elsevier papers: use the number, caption, and page recorded when cropping from the PDF.
- Field and "SEM figure numbers in the sheet" are read from `../00.paper.md`.

**Results** (`scripts/step0_inventory.py` → `data/items.csv`, `data/papers.csv`)

| Item | Value |
|---|---|
| Papers | 61 |
| Figures | 753 |
| Tables | 251 |
| Papers per field | polymer 15, cement 13, ceramic 10, glass 8, field not given 15 |
| Items with empty caption | 0 |
| Items whose caption is only "(continued)" | 9 (later parts of figures spanning several pages. They must inherit the caption of the first part) |
| Items whose page was not found | 20 figures, 2 tables (all PMC papers, because the caption text differs from the PDF) |
| Items with no file | 0 |
| Papers with no field, license, or SEM numbers in the sheet | 15 (Elsevier papers added later) |

**Open issues**
- For the 15 papers with no field, the field must be written in the sheet for per-field statistics to be correct. For now they are marked `construction(no field in sheet)`.
- The 9 "(continued)" items will use the caption of the first part with the same number in Step 1.

---

## Step 1. Figure classification

**Task**: Sort the 753 figures by type. Each type goes to a different place in the KG (SEM → measurement, graph → author numbers, schematic · photo of real object → excluded).

**6 types**

| Type | Meaning | Example |
|---|---|---|
| sem | Figure with SEM images only | 6 cells of fracture-surface images |
| sem_mixed | SEM images + something else | SEM + diameter distribution bar chart, SEM + EDS element map |
| other_microscopy | Microscopy or tomography images that are not SEM | TEM, optical, fluorescence, X-ray CT, EPMA element map |
| graph | Graphs, spectra, diffraction patterns | XRD, FTIR, strength bar chart |
| schematic | Schematics, flowcharts | Manufacturing process diagram |
| photo | Photos of real objects | Specimens, equipment |

**Gold sets (scoring basis)**

| Set | Figures | How it was made |
|---|---|---|
| Gold set | 120 (24 per field) | Randomly drawn; Claude looked at the images directly and labeled the type. For 19 unclear ones, the caption was also checked |
| Unseen set | 60 | Newly drawn after the candidates were fixed. Only labeled for whether SEM is present |
| Disputed figures | 51 (13 of them in the gold set) | All figures where candidates A1 and D gave different answers |

Files: `eval/gold_step1.csv`, `eval/step1_truth_has_sem.json`, contact sheets in `eval/*_sheets/`.

**Candidates tried**

| Code | Candidate | Input | Tool |
|---|---|---|---|
| A1 | Caption rule (strict) | Caption | Regex. SEM only when words such as "SEM", "scanning electron", "BSE" are present |
| A2 | Caption rule (broad) | Caption | A1 + "micrograph", "morphology", "microstructure", "fracture surface" |
| B | Image statistics | Figure | SEM if the share of colorless, textured pixels is above a threshold |
| C | CLIP zero-shot | Figure | open_clip ViT-B/32. Compares the figure's similarity to 6 type-description sentences |
| D | Local VLM | Figure (+caption) | Qwen2.5-VL-7B, vLLM, 1 GPU. About 4 minutes for 753 figures |
| E | Claude | Contact sheets of 12 figures each | Helper agent. No caption |
| F | D + caption-fix rule | Figure + caption | Even if D says SEM, not SEM if the caption mentions only TEM, CT, or optical. SEM if the caption clearly says SEM |

**Result 1: gold set of 120 figures** (34 contain SEM)

| Candidate | Precision | Recall | F1 | 6-type accuracy |
|---|---|---|---|---|
| A1 Caption rule (strict) | 1.00 | 0.76 | 0.87 | 0.76 |
| A2 Caption rule (broad) | 0.97 | 0.88 | 0.92 | 0.78 |
| B Image statistics (best threshold 0.15) | 0.76 | 0.94 | 0.84 | 0.67 |
| C CLIP | 0.31 | 0.65 | 0.42 | 0.43 |
| D Qwen-7B, figure only | 0.83 | 1.00 | 0.91 | 0.88 |
| D Qwen-7B, figure + caption | 0.87 | 1.00 | 0.93 | 0.94 |
| E Claude, figure only | 1.00 | 1.00 | 1.00 | 1.00 |
| F Qwen-7B + caption-fix | 1.00 | 1.00 | 1.00 | 0.98 |

- Precision = share of real SEM among answers of SEM. Recall = share of real SEM that was found. F1 = harmonic mean of the two.
- E's 1.00 is not an independent check, because Claude also made the labels. Read it only as "the same model gave the same answer twice".
- F's fix rule was built by looking at the 5 figures D got wrong in this set. So it was scored again on the set below.

**Result 2: unseen set of 60 figures** (12 contain SEM)

| Candidate | Precision | Recall | F1 | Errors |
|---|---|---|---|---|
| A1 | 1.00 | 0.92 | 0.96 | 1 missed |
| A2 | 0.92 | 0.92 | 0.92 | 1 false positive, 1 missed |
| D Qwen-7B figure + caption | 0.86 | 1.00 | 0.92 | 2 false positives |
| F | 0.92 | 1.00 | 0.96 | 1 false positive |
| C CLIP | 0.29 | 0.75 | 0.42 | 22 false positives, 3 missed |

**Result 3: review of all 51 figures where A1 and D disagreed**

- Of 753 figures, A1 and D gave the same answer on 702 (93 %) and different answers on 51 (7 %).
- Where they gave the same answer, 57 of 57 were correct in the unseen set.
- Who was wrong on the 51 disputed figures:

| Wrong side | What it got wrong | Example |
|---|---|---|
| A1 (caption rule) missed | SEM images whose caption does not say SEM | "Microstructure analysis of plain concrete", "Close view of fiber matrix interaction" |
| A1 false positive | Caption only mentions SEM | "Pore percentages determined by SEM analysis" (graph), "schematic based on SEM observations" (schematic) |
| D (Qwen-7B) false positive | Treats every grayscale image as SEM | TEM, X-ray CT, optical microscope crack images, contact angle images, EDS spectra |
| F (fix rule) false positive | The fix does not trigger if the caption names no instrument | 14 of D's false positives above remain |

**Chosen method and reasons**

1. Run both A1 (caption rule) and D (Qwen-7B, figure + caption).
2. If they agree, use the answer as is (93 %).
3. If they disagree, a stronger judge looks at it (7 %; this time Claude looked at the 51 figures directly).

- Reason 1: A1 has almost no false positives and D almost no misses. They err in opposite directions, so when they agree the answer is reliable.
- Reason 2: Rules alone cannot settle the 51 disputed figures (F got 14 wrong). Someone has to look at the images.
- Reason 3: The expensive judge is used on 51 figures, not 753.
- Dropped candidates: C (CLIP) treats grayscale areas in graphs as SEM, so it is unusable. B (image statistics) is worse than A2.
- Not done yet: whether Qwen2.5-VL-32B can be used as the "stronger judge". The model is still downloading.

**Final result** (`data/figure_types.csv`)

| Type | Figures |
|---|---|
| graph | 416 |
| sem | 112 |
| schematic | 72 |
| photo | 60 |
| sem_mixed | 53 |
| other_microscopy | 40 |
| Total | 753 |

| Field | sem | sem_mixed | Not SEM |
|---|---|---|---|
| polymer (15 papers) | 31 | 13 | 112 |
| cement (13 papers) | 26 | 14 | 150 |
| ceramic (10 papers) | 15 | 9 | 57 |
| glass (8 papers) | 15 | 4 | 49 |
| Field not given (15 papers) | 25 | 13 | 220 |

- 165 figures contain SEM. They appear in 59 of the 61 papers.
- How decided: both methods agree on 595 figures, human check on 158 (gold set 120 + disputed figures 38).

**Comparison with SEM numbers in the sheet** (44 papers that have numbers in the sheet)

| | Figures |
|---|---|
| SEM in both sheet and ours | 109 |
| SEM only in ours | 10 |
| SEM only in sheet | 2 |

- The 2 figures that are SEM only in the sheet are not SEM when you look at them: `10.1038_s41598-026-51323-2` Fig. 6 (graph), `10.3390_polym18172089` Fig. 8 (schematic). Their captions only mention SEM.
- The 10 figures that are SEM only in ours either have no mention of SEM in the caption or have SEM in only some cells. Papers and numbers can be checked with `has_sem=1` in `data/figure_types.csv`.

**Open issues**
- 165 is a file count. Figures spanning several pages and figures with several images are split into separate files, so it is a little more than the number of figure numbers.
- For the 53 sem_mixed figures, only the SEM cells must be picked out (Step 2).
- The 15 papers with no SEM numbers in the sheet could not be compared.

**Supplement: can Qwen-32B replace a human as reviewer?** (tested during Step 2 once the model was ready)

| Candidate | Gold set 120 | Held-out 60 | 38 where the two methods disagreed | All 215 reviewed |
|---|---|---|---|---|
| D Qwen-7B (figure+caption) | 5 wrong | 2 wrong | 16 wrong | 21 wrong, F1 0.857 |
| G Qwen-32B (figure+caption) | 3 wrong | 3 wrong | 7 wrong | 11 wrong, F1 0.921 |

- Qwen-32B did not miss a single figure containing SEM (recall 1.000). All 11 errors are non-SEM figures called SEM.
- It got 7 of the 38 disputed figures wrong, so it cannot fully replace the human check. Disputed figures are still looked at by a human (or Claude).
- Use: as papers grow, it can be a first filter: "drop figures that 32B says are not SEM". Results in `data/step1_qwen32b_imgcap_all.json`.
- The final Step 1 table (`figure_types.csv`) was not changed. 32B differs from the final table on 14 of 753 figures.


---

## Step 2. Panels · scale bars

**Task**
1. Split the 165 figures that contain SEM into panels. Drop graph, element map, and photo cells and keep only SEM cells.
2. Read the panel letter (a, b, …) of each panel.
3. For each panel, read the scale bar text (e.g. 10 µm), measure the length of the scale bar (px), and compute length per px.

**Outputs**
- `data/panels.csv` : one row per panel. Panel letter, box coordinates, scale bar text (two models), scale bar value (µm), bar length (px), length per px, status.
- `data/panels/` : 720 panel crop images. File names are `paper__figN_p01.png`.
- `data/step2_figs.csv` : number of panels and status (confirmed, hold) per figure.
- Gold sets: `eval/gold_step2_panels.csv` (number of SEM panels in 36 figures), `eval/gold_step2_scale.csv` (scale bar text of 36 panels). Both were written by Claude looking at the figures.

### 2-1. Splitting panels

**Candidates**

| Candidate | Method |
|---|---|
| P1 | Cut alternately horizontally and vertically along white margins |
| P2 | Treat each connected region of non-white background as a panel |
| P3 | P2 + find and cut the border line between touching cells |
| P4 | P2 + assume equal cell sizes and cut only where a border line exists at the equal-split position |
| V7 | Ask Qwen-7B for panel boxes, letters, and scale bar text all at once |
| V32 | Ask Qwen-32B the same question |
| Merged | Panel count from V32; box positions from whichever of P4→P3→P2 gives the same panel count as V32. If none, P5 (equal split given the panel count) |

**Results** (36 figures; number of figures where the SEM panel count matches the gold set)

| Candidate | Panel count correct | Notes |
|---|---|---|
| P1 | 20/36 | Cannot split cells that touch with no margin |
| P2 | 26/36 | Same problem |
| P3 | 26/36 | Wrongly cuts along texture inside the image, treating it as a border |
| P4 | 26/36 | Fewer wrong cuts than P3 (32/36 within ±1) |
| V7 | 32/36 | Box positions are off from the real panels |
| V32 | 34/36 | Box positions are off from the real panels |
| Merged | 32 of 33 confirmed correct, 3 on hold | The only method that gets both panel count and position right |

**Chosen method: Merged**
- VLMs get panel count and letters right but box coordinates are inaccurate. In figures where cells touch with no gap, boxes shift to one side. We checked whether the server shrinks the image again; it does not (the number of image tokens matches the size sent).
- Rules get positions right but often get the panel count wrong.
- So the panel count comes from the VLM, the position from the rules, and a figure is confirmed only when both give the same panel count. Otherwise it stays on hold.
- Panel letters and scale bar text were attached to boxes in reading order (top→bottom, left→right).

**Full results** (165 figures)

| | Count |
|---|---|
| Confirmed figures | 142 |
| Figures on hold (panel count mismatch) | 22 |
| Figures where the VLM said there is no SEM panel | 1 (`10.1016_j.cemconcomp.2023.105413` Fig. 13) |
| All SEM panels | 851 |
| Panels with confirmed position | 720 |
| Panels with a panel letter | 750 |

- Box methods used for confirmation: P4 122 figures, P5 9, P2 7, P3 3, P4 (relaxed gray threshold) 1.
- The 131 panels of the 22 figures on hold have only panel letters and scale bar text, no box.

### 2-2. Reading scale bar text

**Candidates and results** (34 panels: 28 with a scale bar, 6 without. 2 whose correct answer could not be read were excluded)

| Candidate | Correct | Wrong | Missed | Read when none | Correctly said none |
|---|---|---|---|---|---|
| T1 Qwen-32B, whole figure | 26 | 2 | 0 | 4 | 2 |
| T2 Qwen-32B, panel crop, prompt A | 27 | 1 | 0 | 3 | 3 |
| T3 Qwen-7B, panel crop, prompt A | 28 | 0 | 0 | 6 | 0 |
| T2b Qwen-32B, panel crop, prompt B | 27 | 0 | 1 | 1 | 5 |
| T3b Qwen-7B, panel crop, prompt B | 28 | 0 | 0 | 0 | 6 |
| T4 Tesseract | 3 | 5 | 20 | 0 | 6 |
| T5 RapidOCR | 13 | 6 | 9 | 0 | 6 |
| T6 EasyOCR | - | - | - | - | - |

- Prompt A included "10 µm" in the answer example. On panels with no scale bar, the model made up "10 µm".
- Prompt B removes the example value and first asks "Is a scale bar visible?". Made-up answers dropped from 6 to 0.
- OCR tools read the small text on SEM images poorly. EasyOCR took over 10 minutes for 36 panels on CPU and raised the load on the shared server, so it was stopped.

**Chosen method: accept only when T2b and T3b give the same value**
- In the sample, every answer where the two models agreed was correct (27 correct, 0 wrong, 7 on hold).
- All 720: two models agree 541, disagree 67 (hold), no scale bar 112.

### 2-3. Scale bar length (px)

**Candidates**

| Candidate | Method |
|---|---|
| B2 | Longest horizontal line segment in the bottom 35% of the panel |
| B3 | Use the width of the bar box given by the VLM as is |
| B1 | Horizontal line segment near the VLM bar box |
| B5 | For each of three text positions (RapidOCR token, Qwen-7B box, Qwen-32B box), pick the nearest line segment; accept only when two or more give the same length |
| B5 + thin lines | B5 plus thin lines brighter or darker than their surroundings as extra candidates |

**Results** (28 sample panels with a scale bar. Claude judged overlay images. `eval/step2_bar_sheets/`, `eval/step2_bar2_sheets/`)

| Candidate | Result |
|---|---|
| B2 | Often picks the border of the instrument info strip or lines inside the image. About 10 correct of the first 24 |
| B3 | The VLM box lands on the text, not the bar. Width is unusable |
| B1 | Finds few (250 of 720) |
| B5 | 11 of 12 confirmed are correct. 1 with a single source is correct. 15 not found |
| B5 + thin lines | 2 newly correct, 4 newly wrong. Dropped |

**Chosen method: B5**
- It has the highest share correct. Panels where nothing is found are left as "text only" so later steps can tell them apart.
- The 1 wrong case picked the yellow background painted behind the scale bar text as the bar.

**Full results** (851 panels)

| Status | Panels | Meaning |
|---|---|---|
| Confirmed | 295 | Text: two models agree + bar: two sources agree. Has length per px |
| Caution | 73 | Text: two models agree + bar: one source. Has length per px |
| Text only (bar not found) | 173 | Scale bar value known but bar not found |
| Hold (text disagree) | 67 | The two models read different values |
| No scale bar | 112 | No scale bar inside the panel |
| No box | 131 | Panels of the 22 figures on hold |

- Scale bar read rate: panels with length per px are 368/851 = 43% (35% counting confirmed only). 51% based on the 720 with confirmed position.
- Per paper: of the 59 papers with panels, 46 gave at least one length per px. 13 gave none.

**Interpretation** (judgment, not verified fact)
- Scale bar text is read well enough. The bottleneck is the bar length.
- Not-found cases are of three kinds: a thin ruler inside the instrument info strip, a bar touching the image edge, and a white bar on a bright background.
- If panels of the same figure have the same magnification, one panel's length per px could be used for the others. This filling-in has not been done yet.

**Open issues**
- The 22 figures on hold have no boxes and cannot be used in Step 4 (measurement). When choosing the 10 papers, choose papers with few such figures.
- One figure in the sample was confirmed with the wrong panel count (`10.3390_nano15110825` Fig. 3: actually 7, confirmed as 6).
- Some of the 112 "no scale bar" panels originally had the scale bar in the instrument info strip, which was cut off when the panel was cropped. Not counted.
- The VLM was also asked for the field width (HFW, View field) in the instrument info strip, but it was not used because it was not verified (`field_width` in `panels.csv`).
- The gold sets are small (36 figures, 36 panels). Rates are rough values.

**Scripts**: `scripts/panels.py`, `step2_panels_run.py`, `step2_panels_eval.py`, `step2_vlm_boxes.py`, `step2_vbox_eval.py`, `step2_panels_final.py`, `step2_ocr.py`, `step2_vlm_crop.py`, `step2_scale_eval.py`, `scalebar.py`, `step2_bar.py`, `step2_bar2.py`, `step2_finalize.py`

---

## Step 3. Experiment table

**Task**
1. Rebuild the sample × variable table from the paper's methods section and tables.
2. Find groups of samples that differ in only one variable (series).
3. For each SEM panel, attach which sample it shows.

**Target 10 papers** (2 per field. Papers where Step 2 gave good panels and length per px were chosen, so the sample is biased toward easy cases)

| Field | Papers |
|---|---|
| cement | `10.1016_j.cemconres.2026.108143`, `10.1039_d6ra06330f` |
| ceramic | `10.3390_ma19153250`, `10.3390_ma19173654` |
| glass | `10.3390_ma18163783`, `10.3390_ma19173570` |
| polymer | `10.3390_polym16141984`, `10.3390_polym18172089` |
| No field in sheet | `10.1016_j.conbuildmat.2025.144991`, `10.1016_j.cemconres.2024.107650` |

**Outputs**
- `data/step3/<paper>/context.json`, `fulltext.txt` : input (body text, methods section, table text, SEM figure captions, panel list). The methods section was cut out with a heading rule for all 10 papers.
- `eval/gold_step3/<paper>.json` : gold set. Samples, variables, series, panel→sample, evidence sentences, confidence.
- `data/step3_cand/<candidate>/<paper>.json` : results per candidate.

**How the gold set was made**
- 5 Claude helper agents took 2 papers each, read the body text, looked at the figures directly, and wrote it down. Not reviewed by a human.
- Total: 148 samples, 130 series, 155 panels. Of the panels, 151 linked to a sample, 2 raw-material images, 2 not linked. Confidence high 144, medium 5, low 6.

**Candidates**

| Candidate | Input |
|---|---|
| Caption only (Qwen-7B, Qwen-32B) | Figure caption + panel letters |
| With body text (Qwen-7B, Qwen-32B) | First build the sample table from the methods section + table text, then attach panels using that list of sample names + caption |
| With figure (Qwen-7B, Qwen-32B) | With body text + the figure file (asks it to read the sample names printed on panels) |
| Claude agent | Full body text + figures. The very method used to make the gold set |

**Results** (7 papers that have sample IDs, 119 panels. Names compared after keeping only letters and digits)

| Candidate | Sample names correct | Series correct | Panel→sample correct | Wrong | Not linked |
|---|---|---|---|---|---|
| Qwen-7B caption only | 0/99 | 0/98 | 40/119 | 11 | 68 |
| Qwen-32B caption only | 0/99 | 0/98 | 55/119 | 43 | 21 |
| Qwen-7B with body text | 39/99 | 6/98 | 56/119 | 18 | 45 |
| Qwen-32B with body text | 41/99 | 8/98 | 83/119 | 8 | 28 |
| Qwen-7B with figure | 39/99 | 5/98 | 70/119 | 10 | 39 |
| Qwen-32B with figure | 41/99 | 8/98 | 100/119 | 9 | 10 |

- With caption only there is no sample table, so even if a condition such as "1200 °C" is read, it cannot be linked to a sample ID (S-1).
- 57 of the 99 sample names come from one paper (`conbuildmat.2025.144991`, 3 fiber types × 2 media × 3 temperatures × 3 durations). Local models could not expand this combination (0–3 names). Looking at the other 6 papers only, Qwen-32B got 41/42.
- 82 of the 98 series also come from the same paper. In the other 6 papers, Qwen-32B got 8/16.
- The 3 papers with no sample IDs (`cemconres.2026.108143`, `d6ra06330f`, `polym16141984`) were left out of the table, because their gold names were written out as conditions and names cannot be compared.

**Chosen method**
- Later steps (4–7) use the gold set (`eval/gold_step3`) as is. It is the most accurate, and this keeps errors of later steps separate from Step 3 errors.
- For automation, the method is to run "with body text + with figure" on a large model. Among local models, Qwen-32B with figure is best (of 119 panels, 100 correct, 9 wrong, 10 not linked). Given the figure, it reads sample names printed on panels and gets 17 more right than with body text only (83). However, local models cannot build sample tables and series with many combinations, so the current judgment is that this part needs a Claude-level model.

**Problems found while making the gold set** (what "panel ↔ sample linking", flagged as the biggest risk in the plan, actually looks like)
- 3 of the 10 papers have no sample IDs. Only conditions (voltage 20 kV, etc.) are in the caption. We have to name the samples ourselves.
- Some papers have only conditions in the caption and sample IDs only in a table (`ma19173654`). Linking requires matching with the table.
- In some papers the panel letters printed on the figure and the body text disagree (`ma19173570` Fig. 3: figure has (g),(h)=G40, body text has (e),(f)=G40). We followed the sample names printed on the figure.
- Some images are reused in a different figure (`polym16141984` Fig. 3 and Fig. 7, `polym18172089` Fig. 3 and Fig. 7, `ma19173654` Fig. 6e and Fig. 9d).
- 2 panels whose caption only says "Ref", so it is unclear which reference sample they are (`conbuildmat.2025.144991` Fig. 6a).
- Even for the same sample, heat treatment conditions or magnification differ between panels. These were recorded as extra panel conditions (`extra`), not in the sample name. When building series, only panels with the same extra conditions should be compared.
- Some automatically read panel letters are wrong (`ma18163783` Fig. 4 first panel; `cemconres.2024.107650` Fig. 7 read row and column titles as panel letters).

**Scripts**: `scripts/step3_prepare.py`, `step3_llm.py`, `step3_eval.py`

---

## Step 4. Measurement

**Task**
1. Choose which measurement technique to use for each panel.
2. Compute with code.
3. Check whether the computation caught the real target by drawing an overlay on the image, and mark pass/caution/hold.

**Outputs**
- `data/measurements.csv` : technique, values (px and µm), check flags, and status for 155 panels.
- `data/step4_overlays/` : files with the original and the overlay placed side by side.
- `eval/gold_step4_technique.csv` : 36 gold technique labels (written by Claude looking at the images).

### 4-1. Choosing the technique

There are 4 techniques: pore (area fraction and size of dark holes), particle (grain size), fiber (fiber diameter), crack (crack length).

| Candidate | Correct (of 36) | Notes |
|---|---|---|
| Caption keyword rule | 24/36 | Cannot choose if the caption lacks the keyword |
| Qwen-7B (panel image + caption) | 33/36 | |
| Qwen-32B (panel image + caption) | 32/36 | |
| Only where the two models agree | 29 of 31 correct | |

- Neither model ever chose "cannot measure (none)". They chose a technique even for images covered with text or showing a single particle.
- Chosen method: use Qwen-7B's answer and flag it when Qwen-32B differs (30 of 155).

### 4-2. Computation

- Code: `scripts/measure.py`. OpenCV and scikit-image. The instrument info strip, text boxes, and colored text are excluded from computation.
- For each technique, two methods (global threshold Otsu, local threshold) are run to see the difference.
- Panel counts: fiber 49, particle 48, pore 47, crack 11.

### 4-3. Checking

**Check method candidates**

| Candidate | Method |
|---|---|
| Rule check | Usable area, number of objects, area fraction range, difference between the two methods, whether length per px exists, whether techniques agree |
| Qwen-7B judges the overlay | Good/partial/bad |
| Qwen-32B judges the overlay | Good/partial/bad |
| Claude judges the overlay | Only 16 (used as reference) |

**Results**

| Candidate | All 155 | Compared with Claude's 16 judgments |
|---|---|---|
| Rule check | Pass 50, caution 98, hold 7 | All 3 holds are bad (correct). The 6 passes are good 0, partial 4, bad 2 |
| Qwen-7B judgment | Good 155 | Says good for everything, so unusable |
| Qwen-32B judgment | Good 73, partial 82, bad 0 | Called 4 of the 9 bad ones good |
| Claude judgment | - | Good 1, partial 6, bad 9 |

- Rules most often triggered: difference between the two methods over 35% 80, technique disagree 30, area fraction out of range 26, no length per px 11, too few objects 9.

**Interpretation** (judgment)
- The weak point of this step is not the check but the computation itself. Simple threshold splitting does not catch the targets properly in paper SEM images.
  - fiber: fibers are thin (3–5 px) or differ little in brightness from the background, so the whole surface is caught instead of the fibers.
  - particle: crystals that touch are split too finely, or one lump is counted as several.
  - pore: dark shadows are caught as holes.
  - crack: large cracks are caught but thin cracks are missed. It is the only technique that got a "good" among the 16.
- The automatic check is also hard to trust. Bad computations are mixed into the rule "pass", and the local VLM almost never says bad.
- So the current measurements are at the level of "a value exists", and this must be kept in mind when comparing with author values (Step 6).

**Candidates to test next** (not done this time)
- Run trained segmentation models (SAM family, Cellpose, etc.) on GPU and compare with the threshold method.
- For papers where original-resolution figures are available (PMC originals), crop panels larger and recompute.
- Add a step that first filters out "cannot measure".

**Scripts**: `scripts/step4_choose.py`, `step4_choose_sheet.py`, `measure.py`, `step4_measure.py`, `step4_overlay_sheet.py`, `step4_judge.py`

---

## Step 5. Author values

**Task**: From the results section, extract the numbers (measured values), observations (descriptions of what is seen), and claims (explanations of causes) written by the authors as separate kinds, and attach the sample each belongs to.

**Outputs**: `data/step5/<candidate>/<paper>.json`. Per item: kind, sample, property, value, unit, direction, figure number, quote from the body text.

**Candidates**

| Candidate | Method |
|---|---|
| Regex | Extract sentences with number+unit; if the same sentence has a sample name, attach it |
| Qwen-7B, prompt A | Give the results section in 4,500-character chunks and extract all statements. The list of sample names is given too |
| Qwen-7B, prompt B | Extract only statements about SEM images and sample properties |
| Qwen-32B, prompt A | Slow, so only 3 papers (`ma19173654`, `ma19173570`, `polym18172089`) |

**Results** (10 papers. No gold set; only things that can be counted automatically were measured)

| Candidate | Items | Numbers | Observations | Claims | Quote appears verbatim in body text | Numbers linked to a sample | Linked sample name is in the list |
|---|---|---|---|---|---|---|---|
| Regex | 403 | 403 | 0 | 0 | 100% | 79/403 (19%) | 79/79 |
| Qwen-7B A | 771 | 172 | 506 | 93 | 535/771 (69%) | 124/172 (72%) | 381/447 |
| Qwen-7B B | 805 | 125 | 680 | 0 | 559/805 (69%) | 109/125 (87%) | 394/418 |

Comparison on the same 3 papers only:

| Candidate | Items | Numbers | Observations | Claims | Quote verbatim | Numbers linked to a sample |
|---|---|---|---|---|---|---|
| Regex | 94 | 94 | 0 | 0 | 100% | 34/94 |
| Qwen-7B A | 159 | 45 | 79 | 35 | 76% | 33/45 |
| Qwen-7B B | 218 | 37 | 181 | 0 | 58% | 31/37 |
| Qwen-32B A | 391 | 214 | 119 | 58 | 62% | 163/214 |

**Chosen method: Qwen-7B prompt A + quote check**
- Only prompt A produces all three kinds: numbers, observations, and claims. Prompt B produced no claims at all.
- Only items whose quote appears verbatim in the body text go into the KG (535 of 771). This filters out items where the model reworded or made up sentences.
- On the same 3 papers, Qwen-32B extracted 4.8× more numbers (214 vs 45). 32B is better for missing less, but it takes hours for 10 papers, so only 3 papers were run this time.
- Regex finds many numbers, but 81% are not linked to a sample and it produces no observations or claims.

**Numbers not linked to a sample**: 48 of 172 (28%) for Qwen-7B A.

**Limitations**
- Whether the extracted items are right (kind classification, sample linking) was not checked by a human. The tables above are only counts and format checks.
- The 31% that failed the quote check include correct items that failed due to line-break or symbol differences.
- The list of sample names came from the Step 3 gold set.

**Scripts**: `scripts/step5_extract.py`, `step5_eval.py`

---

## Step 6. Linking

**Task**
1. For each series, derive the trend of our measurements (increase, decrease, no clear trend).
2. For the same series, read the trend and values stated by the authors from the body text.
3. Compare the two.

**Outputs**: `data/step6_our_trends.csv`, `data/step6_author_qwen7b.json`, `data/step6_author_qwen32b.json`, `data/step6_compare.csv`

**Method**
- Our trend: group only panels in the same figure measured with the same technique. The series must have at least 3 samples. If the rank correlation (Spearman) between sample order and values is 0.6 or more, increase; -0.6 or less, decrease; in between, no clear trend. Panels on hold are excluded.
- Author trend candidates: Qwen-7B, Qwen-32B. They are given the sentences in the body text that mention the figure number plus the next two sentences, and the caption, and asked.

**Results** (19 series for which a trend could be built. From 7 papers. The other 3 papers have fewer than 3 series samples in one figure)

| Model reading author trend | Agree | Disagree | Our trend unclear | Not stated by authors |
|---|---|---|---|---|
| Qwen-7B | 7 | 5 | 6 | 1 |
| Qwen-32B | 6 | 4 | 4 | 5 |

- Chosen method: Qwen-32B. It picks out "not stated" and gives evidence sentences. Qwen-7B sometimes chooses increase/decrease even when the text says nothing (two models agree on 14/19).
- Of the 14 where the authors stated a trend: agree with ours 6, disagree 4, ours unclear 4.
- Only 2 of the 19 series have all measurements at "pass".

**Number comparison** (series where the authors gave per-sample values. Mostly fiber diameter in `polym16141984`)
- 28 value pairs. Median of our value / author value is 1.68×. 14 fall within 0.5–2×.
- 8 values are 7–12× too large. Other panels in the same figure are 1.1–1.3×, and only some panels deviate widely, so it looks like the scale bar (length per px) of those panels was misread (a Step 2 error carried this far). Not verified.
- Values 1.1–1.9× too large look like the effect of fibers being thin (3–5 px) and measured too thick.

**What the 4 disagreements are**
- `polym16141984` Fig. 2 (voltage): authors say decrease, we say increase. Panels with the scale bar problem above are mixed in.
- `ma19173570` Fig. 3 (Ge substitution amount): authors say crystal size decreases, we say increase.
- `polym18172089` Fig. 3, Fig. 7 (glass fiber content): authors say "bubbles become smaller and more numerous", we say pore area fraction increases. The measured quantities differ (size vs area fraction). This is a limit of the design that uses only one representative value per technique.

**Interpretation** (judgment)
- The current 6 agree vs 4 disagree is not at a level where we can say we verified the authors' statements. The causes of disagreement are on our side (scale bar, measurement, choice of quantity), not the authors'.
- Still, the linking itself works: series → panel → measurement → author sentence form one chain, and when a disagreement appears we can trace back to which value of which panel caused it.

**Scripts**: `scripts/step6_edges.py`, `step6_author.py`

---

## Step 7. Evaluation

**Task**: Make HOW / WHY / WHAT questions, have them answered from two KGs, and compare the share of answers with evidence.

**Two KGs** (10 papers)

| KG | Nodes | Edges | Contents |
|---|---|---|---|
| Full | 1,296 | 2,478 | papers 10, figures 113, samples 148, variables 31, series 130, panels 155, measurements 155, author observations 372 · claims 72 · numbers 91, trend comparisons 19 |
| Caption only | 123 | 113 | papers 10, figures 113 (caption text) |

- Files: `data/step7/kg_full.json`, `kg_caption_only.json` (networkx node-link format), `facts.json` (nodes written out as sentences. Full 1,048 sentences, caption only 113 sentences).

**52 questions** (`data/step7/questions.json`)
- Made from templates using the panels and series of the gold set for each paper. WHAT 20 (what does this sample's image show and what are its fabrication conditions), HOW 16 (how does the microstructure change as the variable increases), WHY 16 (why does it change, what mechanism do the authors give).

**How answers are made**
- Select 45 fact sentences that share words with the question, give them to the model, and have it answer citing fact numbers. If the facts contain no answer, it must answer NO_EVIDENCE.
- Candidates: answering model Qwen-7B, Qwen-32B. Full KG, caption only.
- Judging: Qwen-32B checks (1) whether the cited facts contain all of the answer's content, and (2) whether it actually answered what the question asked.

**Results**

| Answering model | KG | Answers with evidence numbers | Evidence supports answer | Supported + answers question | WHAT | HOW | WHY |
|---|---|---|---|---|---|---|---|
| Qwen-32B | Caption only | 33/52 | 11/52 | 11/52 (21%) | 8/20 | 3/16 | 0/16 |
| Qwen-32B | Full | 47/52 | 33/52 | 33/52 (63%) | 19/20 | 8/16 | 6/16 |
| Qwen-7B | Caption only | 39/52 | 11/52 | 10/52 (19%) | 9/20 | 0/16 | 1/16 |
| Qwen-7B | Full | 50/52 | 30/52 | 28/52 (54%) | 18/20 | 6/16 | 4/16 |

- The full KG has 3× as many evidence-supported answers as the caption-only KG (33 vs 11).
- The biggest difference is WHY (6 vs 0). Captions contain no cause explanations.
- Counting only "has evidence numbers" makes the difference look small (47 vs 33), because the model cites a caption and then answers with content not in the caption. So the count with the support judgment is used as the main number.
- Chosen method: answering model Qwen-32B (follows NO_EVIDENCE better), with judging.

**Limitations**
- Questions were made from the gold set's series and panels, which favors the full KG. This must be redone with questions made separately by a person.
- The judge is from the same model family as the answering model. Reading a few directly, the judgments were sound (e.g. `ma19173654` sintering temperature HOW · WHY), but this is not a full check.
- Full-KG answers also cite inaccurate measurements from Step 4 as evidence. "Has evidence" and "evidence is right" are different.
- 8 of the 16 HOW and 10 of the 16 WHY questions could not be answered even with the full KG. Author sentences need to be attached more densely to samples and series.

**Scripts**: `scripts/step7_build.py`, `step7_answer.py`, `step7_judge.py`

---

## 2nd improvement (fixed Step 2 scale bars and Step 4 measurement, reran Steps 6 · 7)

The 1st-round tables and numbers are kept as is in each step above. Below is what was changed afterwards. The 1st-round files are kept in `data/v1/`, `data/measurements_classic.csv`, `data/step2_bars2_B5.json`.

### Scale bar rule (Step 2-3)

**Problem found**: In 8 of the 24 panels of the fiber paper (`polym16141984`), the bar length came out as 13–16 px (other panels in the same figure are about 100 px). The horizontal stroke of the "5µm" text was picked as the bar. All three sources look for the nearest line segment near the text, so they picked the same stroke and got "confirmed". The two sources were not independent of each other.

| Candidate | Method | Correct of 12 sample panels with known length | Fiber paper 24 panels |
|---|---|---|---|
| B5 (1st round) | Nearest line segment to the text | 11 | 8 are text strokes |
| B6 | Longest line segment nearby | 9 | 0 text strokes. Instead a new error appears: picking the border of the text box |
| B7 | If the nearest line segment is shorter than 30% of the text width and a longer segment is nearby, take the longer one | 10 | 0 text strokes (19 values, 5 not found) |

- Chosen method: B7. Its sample score is 1 lower than B5, but it removes one systematic error (text strokes).
- Overall: confirmed 302, caution 66 (1st round 295, 73).

### Adding a segmentation model to measurement (Step 4-2)

**Candidate**: SAM ViT-H automatic mask generation (1 GPU, about 12 minutes for 155 panels). Masks are selected per technique and the same values are computed (`scripts/step4b_sam.py`, `step4b_measure.py`).
- particle: diameter of round, bright masks / pore: area fraction of masks darker than their surroundings / fiber: width of elongated masks / crack: length of dark, elongated masks

**Result 1. Visual judgment of the same 16 as in the 1st round**

| Method | Good | Partial | Bad | No value given (hold) |
|---|---|---|---|---|
| Threshold (1st round) | 1 | 6 | 9 | 0 |
| SAM | 3 | 2 | 5 | 6 |

- SAM catches particles and thick fibers well. On images it cannot handle, it produces almost no masks, which gives "hold". 4 cases where the threshold method caught a whole unrelated surface became hold.
- SAM cannot catch cracks (all 5 bad). It also misses some thin nanofibers.

**Result 2. Comparison with author values** (`polym16141984`, mean fiber diameter given by the authors)

| Method | Value pairs | Median ours/authors ratio | Within 0.5–2× | Max |
|---|---|---|---|---|
| Threshold, before scale bar fix (1st round) | 28 | 1.68 | 14 | 12.6× |
| Threshold, after scale bar fix | 24 | 1.33 | 20 | 5.1× |
| SAM, after scale bar fix | 22 | 1.19 | 19 | 3.2× |
| Combination | 24 | 1.23 | 22 | 5.1× |

**Chosen method: per-technique combination** (`method` column of `data/measurements.csv`)
- particle and pore use SAM. fiber uses SAM if SAM catches 5 or more, otherwise threshold (caution flag). crack uses threshold.
- All 155: pass 95, caution 50, hold 10.
- Reason: in both the visual check and the comparison with author values, the better method differed by technique.

### Results of rerunning Step 6

| | Agree | Disagree | Our trend unclear | Not stated by authors | Series with all measurements pass |
|---|---|---|---|---|---|
| 1st round | 6 | 4 | 4 | 5 | 2 |
| 2nd round | 4 | 1 | 9 | 5 | 8 |

- Disagreements decreased from 4 to 1. This means 3 of the 1st-round disagreements were errors on our side (scale bar, shadows caught as holes).
- Remaining disagreement: `ma19173570` Fig. 3. The authors say crystals get smaller as Ge increases, and in our values only the G40 panel comes out large (0.07, 0.07, 0.62, 0.10 µm). This is the paper where the figure's panel letters and the body text do not match, so a person needs to check whether it is a measurement error or a problem in the paper.
- "Our trend unclear" increased to 9. The differences the authors describe (e.g. fiber diameter 143–212 nm) are smaller than the noise in our values measured from one panel. The current judgment is that it is hard to confirm a trend from a single panel.
- The 4 that agree: holding time and pores (`ma19173654` Fig. 9), ZrO2 and crystal size (`ma18163783` Fig. 4), flow rate and fiber diameter, distance and fiber diameter (`polym16141984` Fig. 3, 4).

### Results of rerunning Step 7

| KG | Supported + answers question | WHAT | HOW | WHY |
|---|---|---|---|---|
| Caption only | 11/52 | 8/20 | 3/16 | 0/16 |
| Full (1st round) | 33/52 | 19/20 | 8/16 | 6/16 |
| Full (2nd round) | 31/52 | 19/20 | 9/16 | 3/16 |

- Fixing the measurements leaves this number almost the same, because this evaluation counts whether evidence exists, not whether the evidence is right. The difference between rounds 1 and 2 (33 and 31) is treated as run-to-run noise on the same questions. WHY varies a lot (6 and 3).
- To see the measurement improvement, separate questions asking "is the value right?" and their answers are needed.

### Still remaining
- SAM cannot catch cracks and thin fibers. A crack-specific method and using original-resolution figures are the next candidates.
- 173 panels still have no bar found, even with B7.
- A value from a single panel cannot confirm the authors' small differences. The authors' measurement method (how many images, how many objects measured) must be extracted from the methods section and considered together.

---

## Overall summary

**Method chosen per step**

| Step | Chosen method | Main reason |
|---|---|---|
| 0 Inventory | PMC originals (JATS) + PyMuPDF rules | 0 missing captions |
| 1 Figure classification | Caption rule + Qwen-7B, human check when they disagree | The 93% where both methods agree can be trusted |
| 2 Panels | Panel count from Qwen-32B, position from rule boxes, confirmed only when counts match | VLM gets the count right, rules get the position right |
| 2 Scale bar text | Accept only when Qwen-7B and 32B give the same value (prompt B) | In the sample, all agreeing answers were correct |
| 2 Bar length | Line segment near the text position, two sources agree, take the longer segment if it is a text stroke (B7) | Removes the error of picking text strokes as the bar. Find rate is low |
| 3 Experiment table | Claude reads the body text and figures | Local models cannot build sample tables and series |
| 4 Measurement | Qwen-7B chooses the technique + SAM or threshold computation per technique + rule check | SAM is better for particles · pores · thick fibers, threshold for cracks |
| 5 Author values | Qwen-7B prompt A + quote check | Produces all three kinds |
| 6 Linking | Rank correlation for our trend, Qwen-32B for the author trend | Picks out "not stated" |
| 7 Evaluation | Qwen-32B answers and judges support | Counting only evidence numbers overestimates |

**Weakest links** (weakest first)
1. Measurement (Step 4): even after the 2nd improvement, only 3 of the 16 visually checked are good. Cracks and thin fibers remain.
2. Scale bar length (Step 2): 43% of panels have length per px. Some wrong values are carried into later steps.
3. Panel ↔ sample (Step 3): the part most worried about in the plan. With Claude, 151 of 155 were linked, but local models top out at 84%, and 3 of the 10 papers have no sample IDs.

**Suggested next steps**
- Measurement: test a crack-specific method and original-resolution figures. Reflect in the design that trend checks are weak because there is only one panel per sample.
- Scale bar: share length per px among panels of the same figure, and validate a way to read the field width from the instrument info strip.
- Have a human review the gold sets (currently all made by Claude).
- The 10 papers are a sample chosen toward easy cases. Before expanding to the other 51 papers, first look at the 22 figures on hold and the 13 papers with no scale bar at all.
- The 15 papers with blank licenses must be checked before their figures are used in public material.

### Supplement (2026-12-09): ran the slide 9 question once each in three setups

- Question: under 6 wt% chitosan/TFA, 20 kV, 10 cm, why do fibers get thicker when the flow rate rises from 0.1 → 0.5 mL/h (`polym16141984` Fig. 3). Model Qwen2.5-VL 32B, temperature 0, 1 run each.
- Model alone: the reason is a generic explanation (more solution per unit time). It answered that the diameter goes 300–500 nm → 800–1200 nm. The paper's values are 180 → 209 nm.
- Caption graph: diameter 180–209 nm correct (written in the caption). Reason is a guess.
- Our graph (1st round): diameter correct. The reason is circular: "because the diameter increased". The authors' reason sentence ("expansion of the initial radius and volume of the electrospinning jet") is not among the 140 graph facts → Step 5 extraction missed this sentence.
- One question, one run, so this is not a comparison experiment. Result file: `data/step7/slide9_flowrate_3arms.json`.

### Supplement 2 (2026-12-09): reran the slide 10 question; our graph gives the authors' reason

- In the first run, our graph failed to give the reason for two reasons.
  1. Step 5 (Qwen-7B) did not extract the reason sentence.
  2. Even when the sentence was extracted, the sample names were written as an "A to B" range, so it was not linked to the samples, and it did not make the top 45 of the word-overlap search (checked after re-extracting with Qwen-32B: it is in the facts but dropped by the search. The answer still had no reason).
- What was fixed: (1) Step 5 for this paper was re-extracted with Qwen-32B prompt A (59 of 107 passed the quote check, 15 claims). (2) Statements whose sample names are written as a range are also linked to those samples, and author claims linked to the samples chosen by the search are added too. The answer prompt is unchanged.
- Result: diameter 180 → 209 nm, reason "expansion of the initial radius and volume of the electrospinning jet" (cites author sentence A8). The model-alone and caption-graph results are the same as in the first run.
- Limitations: one question, one run. The fix was made by looking at this question, so whether the same effect appears on other questions was not checked. The other 9 papers still use the Qwen-7B extraction.
- Script `scripts/slide9_rerun.py`, extraction `data/step5/qwen32b_A_polym16141984.json`, answers `data/step7/slide9_flowrate_3arms.json` (`full_v2`: only extraction changed, `full_v3`: both changed).
