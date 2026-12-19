# Sampling and split search — 2026-12-14/15

Read-only investigation; no messages, issue creation, outreach or signup.

## Official challenge

Miro Challenge 1.25 was reread and both embedded links resolved in the browser. They point to the 2021 FSHNet repository and EMSeek `atomic_defects` on Hugging Face. No separate mask or split link appears on that card.

The challenge is also in the official repository:
https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.25_Reconstruction-Free%20Defect%20Detection%20from%20Sparse%20STEM%20Measurements/1.25_README.md

Snapshot `1f534a229ef7a149782220b2094428c85e434ff6`: recursive tree not truncated; Challenge 1.25 directory contains only its README. That README repeats the card, with no sampling geometry/fraction/seed/tolerance or split assignment. Public issue listing provides no Challenge 1.25 clarification. Saved `hackathon-tree.json`, `official-1.25-README.md`, `challenge-issues.json`, `challenge-branches.json` record the inspected sources.

## FSHNet reference sampling

https://github.com/icthrm/Sparse-Sampling-Reconstruction/blob/53c30f8b9fa68c03ab08edf27ea8c1310b4ced8a/Util.py#L224

Snapshot `53c30f8b9fa68c03ab08edf27ea8c1310b4ced8a`, recursive tree not truncated. No saved sampling-mask or WSe2 split files appear. `samples_multi` generates four random masks, selecting `sample_num` distinct positions in each 8x8 block. `Preprocess.py` selects 3 positions per block, upsamples 512x512 inputs to 1024x1024, and enables added Poisson noise. No random seed is set in the inspected sampler. The supplied `data/test/stem_gt.npy` is that paper's test input; it is **not** WSe2 split metadata and is not used here.

Our masks independently implement only the fixed-per-block geometry, save exact coordinates before inference, and freeze seed 125. Single raw-intensity observation, no resizing or added noise; counts 1,3,6,13 per block. They are provisional, not official challenge masks, and no FSHNet reproduction is claimed. The source files saved under `research/` are read-only reference evidence, not imported or executed by the entry point. No pretrained source or weights enter our algorithms. Reference repository has no LICENSE entry in its inspected tree; reuse permissions remain unresolved.

## EMSeek metadata

https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2

Pinned dataset revision `8f4a987c78af743098459e5d467f2c1b5f5c11b3`: 321 files, 107 per image/label/bbox type. Inspected root and complete WSe2 listing contain no split, acquisition or sampling sidecars. Hugging Face viewer's `/splits` endpoint returns one `default/train` partition, with no validation/test partition. This aggregate imagefolder partition does not establish experimental grouping or a challenge held-out split. Its response is saved as `hf-viewer-splits.json`. Dataset discussion listing contains only the automated Parquet conversion topic.

The dataset card's `iCGY96/EMSeek` repository URL returned 404. The paper points to `PEESEgroup/EMSeek`, whose default branch is **demo**, not main. Inspected snapshot `e46afc5f3199f87a385fd25bd7930e4bf2ccb8ca`, recursive tree not truncated. README, configuration, segmentation controller and mask-tool documentation do not provide WSe2 split mappings or RGB defect-subtype definitions. No split/training manifests appear in that repository tree. These checks do not establish that metadata are unavailable privately or elsewhere.

## Consequences for real-data diagnostics

Frames `1.png`, `2.png`, `3.png` were selected by their existing source filenames for diagnostics, before inspecting real detector metrics. No acquisition IDs are inferred from their numbering. All parent/sequence/official-split values remain null. Full original 1024x1024 frames are used without tiling. No model is fitted and no real-label threshold optimization occurs. These inspected frames are diagnostic data and cannot later be called untouched test data.

The supplied YOLO files use class 0 for boxes covering both blue and green foreground regions. Frame 1 has 162 blue and 5 green components and 167 boxes. Frame 3 has 120 blue and 10 green components, with a touching cross-color pair grouped into one box (129 boxes total). The initial per-color correspondence assertion caught that exception; the corrected audit checks the supplied box centers and extents one-to-one against bounding rectangles of connected components of the foreground union, to within 0.002 px rounding tolerance. YOLO edge-coordinate centers are converted to integer array-center coordinates by subtracting 0.5. Palette component counts and their distances remain separate in the audit. This describes how the supplied class-0 boxes were constructed; it does not establish either color's biological meaning. Matching tolerance 5 px and detector settings remain provisional and uncalibrated physically.

Outstanding official-result blockers: challenge mask/settings provenance, parent/experimental sequence identities and official grouped split assignments if provided, and annotation target semantics. Current real-data metrics are a matched whole-frame diagnostic under declared provisional settings, not held-out performance.
