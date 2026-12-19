# Attribution, licences and provenance

This folder is the Challenge 3.10 (SPM Tip Degradation Detection) runtime package of Team
MoteForge — Peter Zhou (Team Lead), Houxi Zhou — for the 3rd Machine Learning for Microscopy
Hackathon (December 2026). All work was done during the hackathon; no pre-hackathon material,
private data or pre-trained model is used.

## Official challenge materials (not redistributed here)

- Participant package `challenge_3_10_participants_gated_only`: digital twin simulator
  (`code/simulator/`), evaluation harness and baseline (`code/evaluation/`), gated
  `.afmr` scans and manifests. The package's own terms apply; this repository does not
  redistribute any of its data or code trees except as noted below.
- `detector_core.py` in this folder adapts functions from the official
  `code/evaluation/baseline.py` (`apparent_log_radius`, `RiseTracker`, `level_image`,
  `erode_rows`, `cone_sphere_kernel`, `cap_profile`, `opening_1d`, `upsample`,
  `combine_channels`) — same mathematical definitions, rewritten and trimmed for this
  submission. Attribution: Challenge 3.10 participant package (Mohtadin Hashemi,
  Auburn University, 2026). The package did not ship a separate LICENSE file; this
  attribution is given for provenance and the official terms govern those functions.
- `synth_gen.py` (under `training/`) imports the official `simulator` package (surfaces,
  tips, twin) at runtime from the participant package; synthetic scans are generated with it.

## Datasets referenced by the challenge

- `afMLevel-data` (Heath-AFM-Lab), CC-BY-4.0 — experimental AFM scans used inside the
  official participant package (validation/test mixes). Not redistributed here.
- SimuScan v0.1.0 surfaces — as distributed in the official participant package.

## Our code and models

- Runtime files in this folder (listed in `README_v7_2.md`) — original work of Team MoteForge,
  released under the MIT License (see `LICENSE`), except the adapted official functions
  noted above.
- Python libraries: inference is NumPy/SciPy-only (no PyTorch, no scikit-learn, no joblib at
  inference time) plus the Python standard library; versions used for the reported results
  are NumPy 2.3.5 and SciPy 1.18.1. Training only: pandas, scikit-learn, joblib; matplotlib
  for figures only.

## Figures

`figures/*.png` are produced by `make_figures_310.py` from public validation predictions.

## Runtime components and provenance

Implemented during the hackathon: `faststep.py` (physics row-difference step branch),
`fusion2.py` + `fusion2_calib.json` (causal exceedance fusion), `synthseq/` (row-feature +
memory MLP trained on organizer-simulator strips), `ghost.py`/`ghost_feats.py` +
`ghost_model_synth0.npz` (double-tip ghost expert trained on simulated strips),
`classifier2.py` + `classifier2_model.npz` (trigger-aligned MLP + exported v6-synthetic
HGB), `online_expert.py`, `v6_cls.py`/`v6_cls_model.npz`, `recon_v7.py` (shape-constrained
radius fit + erosion reconstruction), plus NumPy exports of the earlier v6 HistGBDT models.
Training data: organizer-simulator strips (60% analytic surfaces + 40% procedural
look-alikes we wrote ourselves), synthetic training scans generated with the simulator, and
the public train split (150 scans, labels from the public manifest). No third-party
submission code or data was copied; no hidden-test labels were accessed. Inference is
NumPy/SciPy-only (no PyTorch, no scikit-learn, no joblib at inference time) plus the Python
standard library, and deterministic.
