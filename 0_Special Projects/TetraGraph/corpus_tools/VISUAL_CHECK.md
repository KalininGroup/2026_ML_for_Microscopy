# Checking SEM figures and SEM imaging conditions by eye

`find_sem.py` labels figures from their captions and text. Many SEM figures are
missed this way: the caption may not say "SEM", or an EDS/EBSD figure may contain
an SEM image of the mapped area. For the superalloy corpus we therefore checked the
figures by looking at the images, using Claude agents that open each image
file. This step is not a script. It is a procedure with fixed instructions,
described here so it can be repeated on another download of the corpus.

## 1. SEM or not, from the image

**What to check.** Start from `sem_figures.csv` (output of `find_sem.py`). Put
every figure into a batch of about 80 images, except:
- figures whose caption names SEM. We image-checked 30 of these and all 30 were
  SEM, so the caption is trusted.
- nothing else. Figures with graph-like captions (curves, XRD patterns,
  stress-strain) should be checked too: 1 in 40 of them contained an SEM panel.

**Hidden controls.** Mix about 5 figures already known to be SEM into each batch,
without telling the agent. Count how many it labels SEM. If one is missed, re-check that batch.

**Batch file.** A JSON list of `{"key": "<pii>/<fig_id>", "low": "<path to
<fig_id>_low.jpg>", "high": "<path to <fig_id>.jpg>"}`. Keep the caption out of
the batch, so the label comes from the image only.

**Instructions given to each agent** (replace `N`):

```
You are labelling figures from materials-science papers (nickel superalloys) by
LOOKING at the images. Decide whether each figure contains scanning electron
microscope (SEM) images. Many of these figures are graphs/plots, TEM, optical, XRD
or EPMA figures; the question is whether any panel is an SEM image.

Input: batchN.json, a list of {key, low, high}. Open `low` first; open `high`
only when the low one is too small to decide. Judge from the image only. Look at
every image; do not skip or guess without looking.

Labels:
- "sem": every micrograph panel is SEM (SE/BSE images, fractographs, powders,
  surfaces, cross-sections, precipitates).
- "sem_mixed": at least one SEM panel plus other panel types (plots, EBSD/EDS
  colour maps, optical or TEM images, schematics). An EDS/EBSD figure with a
  grayscale SEM image of the mapped area counts as sem_mixed. A plot with a small
  SEM inset also counts as sem_mixed.
- "not_sem": no SEM panel. Say what it is in `types`.
- "unsure": you really cannot tell; explain in `note`.

Cues:
- SEM: grayscale, 3D-looking topography with bright edges (SE), or flat
  atomic-number contrast (BSE); often a data bar with HV/kV, WD, Mag, Det (SE,
  BSE, ETD, InLens, CBS) and maker names (ZEISS, TESCAN, JEOL, FEI, Hitachi).
- Optical (OM): often colour or sepia, flat, etched grain boundaries or
  dendrites, no SEM data bar; scale bars usually 50 µm and up.
- TEM/STEM: thin-foil contrast, dislocation lines, diffraction-spot patterns,
  lattice fringes, nm scale bars, HAADF.
- EBSD: coloured orientation maps, grain-boundary maps, band-contrast maps, pole
  figures. EDS: coloured element maps or spectra.
- Also: graph/plot, schematic, photograph, simulation output.

Per figure record: multipanel (bool), types (list from: SEM, OM, TEM, EBSD, EDS,
APT, graph, schematic, photo, simulation, other), info_bar (bool: SEM data bar
with settings visible), info_bar_text (settings exactly as readable, else empty;
never guess digits), confidence (high/medium/low), note (short, only if useful).

Write resultN.json, one object per input item:
{"key","label","multipanel","types","info_bar","info_bar_text","confidence","note"}.
Check it has exactly as many entries as the input and every key appears once.
```

Run agents in parallel, one per batch. Give each agent its own scratch folder.
Agents that share a scratch folder overwrite each other's temp files. After
they finish, check that every result file has exactly the keys of its batch.

**Final label per figure** (`sem_figures_final.csv`, column `sem_final`):
- `yes`: the image check says `sem` or `sem_mixed`, or the figure was not
  image-checked and its caption names SEM.
- `epma`: the caption says EPMA or electron probe. These are backscattered
  images from an electron probe microanalyser. They look like SEM BSE images,
  and agents labelled them inconsistently, so they are kept apart.
- `unsure`: the image check says `unsure`.
- `no`: everything else.

`info_bar_text` keeps the settings printed on the image (kV, WD, magnification,
detector). This is often the only record of how a figure was taken.

## 2. Same specimen under different SEM conditions

Goal: find papers that can support questions such as "what changes if the
voltage, detector, working distance or magnification is changed?".

**Input per paper** (one JSON object; about 27 papers per agent): pii, title,
the captions of all SEM figures from step 1 with `[image data bar: ...]`
appended when present, the SEM-parameter sentences from `find_sem.py`, and the
paragraphs that refer to each SEM figure (`figures.get_mentions`).

**Criteria** (each yes/no, with a verbatim quote and figure ids for every yes):
1. voltage: SEM images of the same specimen at two or more accelerating
   voltages. One kV for imaging and another for EBSD, EDS, FIB or EPMA does not
   count.
2. detector: the same specimen or region with different signals (SE vs BSE,
   InLens vs SE2, ETD vs CBS). An SEM image plus an EDS/EBSD map does not count.
3. wd_tilt: the same specimen at different working distances or tilt angles.
   The standard 70° EBSD tilt does not count.
4. magnification: the same specimen/region at low and high magnification,
   stated in the caption or text ("(b) higher magnification of the boxed area in
   (a)").

For 1–3 the agent also records whether the paper says the same spot was imaged
both ways. A script then checks that every quote appears word for word in the
paper's text.

**Manual review.** Every yes for voltage, detector or wd_tilt was re-read by
hand and given a tier:
- `clear`: the paper states that the same region was imaged under both
  conditions.
- `possible`: same specimen but different features, conditions that change
  together, or evidence only from the image data bar.
- `no`: otherwise.

Result: `sem_condition_papers.csv` (columns pii, title, voltage_detector_tilt,
reason, voltage, detector, wd_tilt, magnification, magnification_evidence).

## Outputs (not in git)

All under `corpus/_analysis/`:

| file | content |
|---|---|
| `visual/batchN.json`, `visual/resultN.json` | image-check inputs and agent labels |
| `visual/_key*.json` | which figures went into which batch, incl. hidden controls |
| `sem_figures_final.csv` | final SEM label per figure, with how it was decided |
| `conditions/` | condition-review inputs and agent results |
| `sem_condition_papers.csv` | condition-variation tier per paper |
