# E19: new images, new labels. Choices fixed before any chosen image was opened, labelled or predicted

Written 2026-12-16 03:18 EST. This is the first test in this entry on metal no model and no design decision has seen.

## Images

Two public records by Guitar and Nayak (Saarland), both CC BY 4.0: Zenodo 17952701 (26.6 % Cr, 2.53 % C) and 17722651 (15.8 % Cr, 2.43 % C). BSE, 10 kV, long dwell, modified Murakami etch. During the search, a research agent opened some images; those are excluded: 26 % Cr: 980_10_6h 001, 002, 005; 980_10_0h 001; 900_10_6h 001; 980_1_6h 001; 800_1_0h 002. 16 % Cr: 980_10_0h 001; 980_15_30min 002.

Eight images, one per condition. **Rule: the highest-numbered high-resolution BSE image of the condition that is not excluded** (full-size, no low-magnification or second versions).

| # | Alloy | Condition |
|---|---|---|
| 1 | 26 % Cr | 980 C, 10 C/min, 6 h |
| 2 | 26 % Cr | 980 C, 1 C/min, 6 h |
| 3 | 26 % Cr | 980 C, 10 C/min, 0 h, furnace-cooled (if absent: water-quenched) |
| 4 | 26 % Cr | 900 C, 10 C/min, 6 h |
| 5 | 26 % Cr | 800 C, 10 C/min, 0 h, water-quenched |
| 6 | 16 % Cr | 980 C, longest hold in the record |
| 7 | 16 % Cr | 980 C, 0 min |
| 8 | 16 % Cr | 800 C, 0 h |

If a condition does not exist, take the nearest one in temperature, then hold time, and say so. An image is dropped only if the file cannot be read.

## Preparation

Info bar cut off. Resized (area averaging) from its own pixel size to 19.2 nm/px, the Detail scale of the training data. Central 2048 x 2048 px square, split into four 1024 x 1024 crops. No other processing.

## Labels

Drawn by people who have not seen any model output on these images, on the whole 2048 square: carbide, shell (a separate band at the carbide edge, if visible) and unsure. Reference fraction = carbide + shell; unsure pixels are left out of fraction and IoU. Also reported without the shell. If two people label the same image, the reference is the first complete set by the named labeller, and the difference between people is reported as the label noise.
**No model may be run on these images, by anyone or any script, before the label files are saved and their SHA-256 is written in this repository.**

## Models and rule (frozen, nothing retrained or tuned)

- Primary: the starter-only outer models (runs/), three folds x seeds 0 to 2. Also E15, E16, E17, reported next to it.
- Inference as before (8 transforms, p > 0.5, z-score per 1024 crop). Image fraction = mean over its four crops.
- The three trainings of one fold form one reader, as in E12. Each fold is one reader: three readers per model set; results as mean and range over the readers.
- There is only a slow scan, so only the accept-or-abstain step is tested: accept if the three fractions agree within 2.5 pp.
- Second rule, also fixed now: accept if all nine models (three folds x three seeds, trained on different metal) agree within 2.5 pp.

## What is reported

Fraction error per image and crop, IoU, signed error, relative error (these fields have little carbide, so a small error in points is easy), accepted images, wrong accepts (over 5 pp), and the largest accepted error. Comparisons: the starter's Otsu and fitted threshold, and always answering the mean training fraction.

**Reading fixed in advance.** "Transfers": starter-only mean error at most 5 pp, mean IoU at least 0.6, and no wrong accept by the three-trainings rule in any reader. "Fails safely": it does not transfer, but at most one wrong accept in all. Otherwise: "fails".

## Limits known now

Same laboratory, microscope type and alloy family: new conditions, not an independent lab. The etch is new to the models, so a failure may come from the etch. No fast scans, so the fast-against-slow decision is not tested. The labels are ours.

## Added 2026-12-16 04:05 EST, before any label or model output

- Images fetched; no substitution. Rows 6 and 7 had two candidate folders (10 C/min water-quenched taken; reason in results/e19_new_metal/manifest.csv). Row 8 has 15.625 nm/px, the others 12.5; all resized to 19.2.
- The eight images were viewed (not labelled, no model run) to write the instructions. They are centred on the matrix and hold little eutectic carbide. Added to the instructions: large grey patches with fuzzy or ragged edges inside the bright metal are matrix (retained austenite and its transformation products, our reading), not carbide; pores are left empty.
- Expected difficulty, written before any prediction: the models have never seen so many coarse secondary carbides, nor grey matrix patches of this size, nor this etch. False carbide is the likely failure. The question that matters most is whether the agreement rule refuses those images.

## Added 2026-12-17 01:47 EST: labels received, before any model output

- **Labeller:** Chenxuan Zhang (team member), alone, on the labelling page, between 16 Dec 16:21 (page sent) and 22:59 EST (last export). The rules above were pushed to the public repository at 16:22:58 EST. They sent several exports while working. The reference is the last one (22:59 EST), because it is the only one that holds all five images they finished; in an earlier one image 2 was still being worked on. Checksums: `logs/e19_labels_sha256.txt`.
- **Five of the eight images are labelled:** rows 5, 1, 8, 3 and 7 of the table above (the page showed them as images 1 to 5 in a shuffled order, and they were labelled in that order). Rows 2, 4 and 6 have no labels and are not read. They are missing because time ran out, not because of any result: no model has been run on any of the eight.
- The readings fixed above ("Transfers", "Fails safely", "Fails") are applied unchanged to the five images.
- The labels were looked at once over the images (01:47 EST, no model output) and are used as they came. Small flaws seen and left in: in row 3 a dark carbide at the lower left edge and in row 7 one small carbide at the bottom are not marked; in row 1 a few dozen small blocks inside the matrix, which are probably secondary carbide, are marked as carbide. Each is well under 1 point of area.
- No second person labelled these images, so label noise between people is unknown.
- Run once: `scripts/e19_predict.py --labeller "Chenxuan Zhang" --allow-partial`, then `scripts/e19_score.py`.
- A substitute test with published masks of sister images was being prepared tonight and was dropped when these labels were found; it only listed file names, and opened no image.

## After the run (2026-12-17, run 01:48 to 01:53 EST, once)

Labels, checksums and the choices above were committed at 01:47:33 EST (d0071fd) and pushed at once, before the first model read an image at 01:47:46 (`results/e19_new_metal/predict_provenance.json`).

- **Verdict by the fixed reading: "Transfers".** Starter-only models: mean error 2.25 points (limit 5), mean IoU 0.621 (limit 0.6, so only just), no wrong accept in any of the three readers. 11 of 15 readings were accepted, the largest error among them 1.59 points. The only reading more than 5 points off (row 8, reader without AsCast: 29.1 % against a label of 7.7 %) was refused: its three trainings spread over 8.1 points.
- **Expected difficulty, checked:** we expected false carbide on secondary carbides and grey matrix. It happened once, on the grey matrix patch of row 8, in one reader.
- **What it does not show.** The fields hold little carbide (1.4 to 17.5 %), so 5 points is an easy limit: an answer of "0 %" would be within 5 points on 3 of the 5 images and 6.7 points off on average. The mean relative error is 37 %. No fast scans exist, so only accept or refuse was tested. One labeller; same laboratory and alloy family; five images, and the 15 readings are three model sets on the same five images.
- The retrained models (E15, E16, E17) also make no wrong accept here; E15 misses the mean-error mark (5.37 points).
