# Machine learning for microscopy: SEM figures → measurements → knowledge graph (pilot)

A pilot pipeline that reads SEM (scanning electron microscopy) figures from 61 materials papers (cement/construction and polymer), measures microstructure features in the images, links them to the samples and the authors' own statements, and builds a small knowledge graph (KG) that a language model can answer questions from.

The full step-by-step record (what was tried, the numbers, and what was chosen and why) is in [`pilot/PILOT_LOG.md`](pilot/PILOT_LOG.md).

The plan for the next stage is in [`DIRECTION.md`](DIRECTION.md).

## Pipeline

| Step | Scope | What it does | Chosen method |
|---|---|---|---|
| 0 Inventory | 61 papers | List every figure and table with its caption (1,004 items) | PMC originals (JATS XML) + PyMuPDF rules for PDFs |
| 1 Figure classification | 61 papers | Find figures that contain SEM images (165 figures) | Caption rule + Qwen2.5-VL-7B; human check where they disagree |
| 2 Panels and scale bars | 61 papers | Split figures into panels, read scale-bar text, measure bar length → µm per px | Panel count from Qwen2.5-VL-32B, positions from rule boxes; text accepted only when 7B and 32B agree; bar = segment nearest the text (rule B7) |
| 3 Experiment table | 10 papers | Sample table, series, panel → sample links | Read from the text and figures (local models were not good enough) |
| 4 Measurement | 10 papers | Pores, particles, fibers, cracks per panel; rule checks give pass / caution / hold | Qwen-7B picks the technique; SAM or threshold segmentation per technique |
| 5 Author values | 10 papers | Numbers, observations and claims from the results section | Qwen-7B prompt A + check that each quote appears verbatim |
| 6 Linking | 10 papers | Compare our measured trend with the authors' stated trend per series | Rank correlation for our trend, Qwen-32B for the authors' trend |
| 7 Evaluation | 10 papers | Build a full KG and a caption-only KG, ask 52 questions, judge whether answers are supported | Qwen-32B answers and judges |

Main result: with the full KG, 31–33 of 52 answers were supported by the cited evidence, versus 11 with the caption-only KG (Qwen-32B). The weakest links are measurement (Step 4) and scale-bar length (Step 2); see the summary at the end of the log.

## Repository layout

```
00.paper.md               paper sheet: DOI, domain, who added it, access, SEM figure numbers
LICENSES_papers.csv       license of every paper (checked via Crossref) and whether its figures are included
figure/<paper>/           figures (png/jpg/webp) and tables (html/png) extracted from each paper
pilot/
  PILOT_LOG.md            step-by-step run log
  scripts/                one script per step (step0_… to step7_…) + shared modules
                          (panels.py, scalebar.py, measure.py)
  data/                   per-step outputs (CSV, JSON), panel crops, measurement overlays, SAM masks
  eval/                   gold sets and per-candidate scores
  docker/Dockerfile       runtime environment
```

Key tables in `pilot/data/`: `papers.csv`, `items.csv` (all figures/tables), `figure_types.csv` (Step 1), `panels.csv` (Step 2, incl. µm per px), `measurements.csv` / `measurements_sam.csv` (Step 4), `step6_compare.csv` (Step 6), `step7/` (KG, facts, answers, judgments).

## What is not included

- **Paper PDFs.** Get them from the DOIs in `LICENSES_papers.csv` and place them in `paper/` (file name = DOI with `/` replaced by `_`, e.g. `10.3390_polym15214307.pdf`).
- **Figures of one paper that is not open access** (`10.1016/j.cemconres.2026.108142`). Its text-derived rows (captions, labels, results) remain in the CSV/JSON files.
- Contact sheets used for manual review (`eval/*_sheets/`), full-page PDF renders used for debugging, and model weights (SAM ViT-H, EasyOCR, CLIP); these are produced again when the scripts run.

## Downloading a paper corpus (Elsevier)

`corpus_tools/` downloads papers through the Elsevier API (needs your own API key) and reads figure information back from the XML. Downloaded papers are not part of this repository.

```bash
python3 corpus_tools/fetch_elsevier.py --dois corpus_tools/superalloy_dois.txt --out corpus --keys my_keys.txt
```

Result (one folder per paper; `<fig_id>` is the id of `<ce:figure>` in the XML, e.g. `fig1` or `f0005`):

```
corpus/<Journal_Name>/<pii>/<pii>.xml
corpus/<Journal_Name>/<pii>/<fig_id>.jpg       high quality
corpus/<Journal_Name>/<pii>/<fig_id>_low.jpg   low quality
corpus/manifest.csv                            what was downloaded per DOI
```

Captions are read from the XML when needed:

```python
from corpus_tools.figures import list_figures, get_caption, get_mentions
paper = 'corpus/Journal_of_Materials_Research_and_Technology/S2238785421015246'
get_caption(paper, 'fig2')    # caption text
get_mentions(paper, 'fig2')   # paragraphs that refer to Fig. 2
```

To find SEM figures, the paragraphs that refer to them, and sentences that state SEM parameters (kV, working distance, magnification, detector, microscope maker/model; spaCy NER with a maker/model list):

```bash
docker build -t micro-spacy:1 -f corpus_tools/Dockerfile.spacy corpus_tools
docker run --rm -v "$PWD/corpus_tools":/tools:ro -v "$PWD/corpus":/corpus micro-spacy:1 \
    python /tools/find_sem.py --corpus /corpus --out /corpus/_analysis
```

See the docstrings in `fetch_elsevier.py`, `figures.py` and `find_sem.py` for all options and output columns.

Text-based SEM labels miss many figures. To check figures by eye and to find papers that image the same specimen under different SEM settings, follow [`corpus_tools/VISUAL_CHECK.md`](corpus_tools/VISUAL_CHECK.md).

## Running

The scripts expect the repository root to be mounted at `/work` inside the container:

```bash
docker build -t micro-pilot:1 pilot/docker
docker run --rm -v "$PWD":/work -w /work/pilot micro-pilot:1 python3 scripts/step0_inventory.py
```

VLM/LLM steps call an OpenAI-compatible endpoint (vLLM serving Qwen2.5-VL-7B/32B-Instruct, default `http://localhost:8431/v1/chat/completions`); the model name and URL are passed on the command line as shown in each script's docstring. SAM (Step 4b) uses the `transformers` mask-generation pipeline (e.g. `facebook/sam-vit-huge`) and needs a GPU.

## Notes and limits

- The gold sets in `eval/` were labeled by Claude looking at the images, not yet by a human expert.
- The 10 papers used from Step 3 on were chosen toward easier cases.
- Some status and flag values in the data were translated from Korean to English for this release (e.g. `pass` / `caution` / `hold`); scripts and data use the same English values.

## License

Figures in `figure/` and the panel crops and overlays in `pilot/data/` are taken from the cited papers and remain under each paper's license (CC BY 4.0 / 3.0, or CC BY-NC 4.0 for two papers); see `LICENSES_papers.csv` for the source and license of each. Credit the original authors when reusing them.
