# SEM images → knowledge graph: next steps

- Written: 2026-12-15
- Based on the Slack discussion with Zaki (2026-12-15). Zaki agreed with this plan.
- Next: the hackathon starts tomorrow morning (New York time), with a materials domain expert joining.

## Terms

| Term | Meaning |
|---|---|
| Knowledge graph | Pieces of information (materials, conditions, images, ...) as points, with the relations between them as lines |
| SAM | An AI model that finds particles or pores in an image and draws their outlines. We used the outlines to measure size |
| Caption | The text under a figure in a paper |

## Where we are (done in the pilot)

- Built a knowledge graph from 10 papers. Full record: [`pilot/PILOT_LOG.md`](pilot/PILOT_LOG.md).
- Each paper's graph is separate. Even when the same material or condition appears in two papers, they are not connected.
- Different names for the same thing are not grouped. As a result, only 381 of the 712 author statements that name a sample (54%) are linked to that sample.
- The graph contains 155 values measured from images, and 118 of them were measured with SAM.

## Update (2026-12-15): superalloy corpus

Decisions since the plan above:
- The domain expert works on superalloys. The expert's own papers are kept for testing only.
- No graph is built for now. First: download papers, find SEM figures and where they are referred to, and find sentences stating SEM parameters.

Done:

| Task | Result |
|---|---|
| Download (`corpus_tools/fetch_elsevier.py`) | 159 open-access superalloy papers (J. Alloys Compd. 13, JMRT 146): full-text XML and PDF for all; 2,174 figures, each in high and low quality |
| SEM figures from text (`corpus_tools/find_sem.py`, caption + referring paragraphs) | 2,172 figures: SEM 292, likely SEM 75, unclear 311, not SEM 1,494. 113 papers have at least one SEM figure |
| SEM figures checked by eye ([`corpus_tools/VISUAL_CHECK.md`](corpus_tools/VISUAL_CHECK.md)) | 1,910 of 2,172 figures checked from the image; the other 262 have captions that name SEM. Result: **SEM 687**, EPMA backscattered images 15 (kept apart), unsure 5, not SEM 1,465. **150 papers** have at least one SEM figure |
| Where SEM figures are referred to | Found for 291 of the 292 text-labelled SEM figures (paragraph and section title) |
| Sentences stating SEM parameters (spaCy NER + microscope maker/model list) | 233 sentences in an SEM context, from 130 papers. Voltage (kV) stated in 75 papers, maker or model in 122, working distance in 13 |
| Same specimen under different SEM conditions (all 150 papers; agents with verbatim quotes, then manual review) | Voltage, detector or tilt/working distance: **4 clear, 7 possible**. Low vs high magnification of the same region: **70 papers** |

Notes:
- Text alone misses many SEM figures: 400 of the 687 were not labelled SEM from the text and were confirmed only by looking at the image (captions without "SEM", EDS/EBSD figures with an SEM image of the mapped area, schematics with SEM panels).
- Accuracy check: 65 figures already known to be SEM were hidden among the images; all 65 were labelled SEM.
- EPMA: images from an electron probe microanalyser look like SEM backscattered images. They are labelled separately; whether to count them as SEM is open.
- Changing voltage or detector on the same specimen is rare in this corpus (11 papers in total). Magnification changes are common. Questions about SEM settings should therefore mostly be about magnification.
- 28 SEM figures show the microscope's data bar (kV, WD, magnification, detector) on the image. It is sometimes the only record of the settings.
- The general spaCy model alone tags microscope makers poorly (e.g. "Zeiss" as a nationality), so a list of makers and models is added to it.
- Papers, figures and analysis outputs are not in this repository; run the scripts and follow `VISUAL_CHECK.md` to reproduce them.

## Next steps (in order)

### 0. Remove SAM results

Take the SAM measurements out of the graph. SAM can't yet separate objects accurately across different kinds of images (Zaki's point). We won't use it for new papers either.

### 1. Make questions

Decide which questions to ask, based on an image, its caption, and the paper text. Zaki's standard questions and where to look for answers:

| Question | Where to find the answer |
|---|---|
| What is the research objective of this paper? | Title, abstract |
| What is the material studied in this image? | Image, caption, paper text or table that refers to the image |
| What is the imaging protocol followed to make this image? | Image, caption, paper text or table that refers to the image |
| What properties are measured for this material? | TBD |
| What information is available about the material's microstructure? | TBD |
| What phenomenon is shown in the image? | TBD |
| What is the reason behind the phenomenon observed in the image? | TBD |

Extra question: "What would happen if the SEM parameters (voltage, working distance, magnification) were changed?" We'll use this only for papers where the same specimen is imaged under several conditions.

An AI model generates the questions from the image, caption and paper text.

### 2. Extract information

From each paper, extract:

- the material
- processing conditions
- testing conditions
- what the image shows
- how that affects the material's behavior

To decide with the expert: what to extract and how. For example, whether to organize it as "processing → structure → properties → performance."

### 3. Match names

Group different names for the same sample or material into one, e.g. "S-1" and "S1". Different crystal phases are different materials and stay separate, e.g. α-Si3N4 and Si3N4.

To decide with the expert: how far to use public material databases (Materials Project, PubChem).

### 4. Connect information

Link the extracted information together. If two papers share a material, connect them too.

To decide with the expert: what to connect to what, and with which relations.

### 5. Find answers

When a question comes in, don't search the whole graph. First pick the parts that look relevant, then find the answer there.

To decide with the expert: how to pick the relevant parts: by word overlap (BM25), by similar meaning (embeddings), or by relations extracted automatically from sentences (OpenIE).

### 6. Evaluate

- Set aside a few papers from each domain and ask questions picked from step 1.
- Another AI model and a human both check whether the answers are correct.

## To prepare before the hackathon

- Draft the TBD cells in the step 1 table.
- Find how many of the 61 papers image the same specimen under several SEM conditions.
- An example for the expert: the information extracted from one figure, and the questions made from it.

## Not decided yet

- Which AI model we will train and evaluate during the hackathon. So far the discussion only says we need time to train and evaluate a model.
