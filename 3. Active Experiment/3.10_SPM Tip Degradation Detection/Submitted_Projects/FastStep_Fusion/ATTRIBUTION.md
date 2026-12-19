# Attribution, licences and provenance

This repository is the Challenge 3.10 (SPM Tip Degradation Detection) entry of Team
MoteForge — Peter Zhou (Team Lead), Houxi Zhou — for the 3rd Machine Learning for
Microscopy Hackathon (December 2026). All work was done during the hackathon
(December 14–17, 2026); no pre-hackathon material, private data or pre-trained model is used.

## Official challenge materials (NOT redistributed here)

- **Participant package `challenge_3_10_participants_gated_only`**: digital-twin simulator
  (`code/simulator/`), evaluation harness (`code/evaluation/`), gated and public `.afmr`
  scans and manifests. The package's own terms apply. This repository does not redistribute
  any of its data, truth files, submission templates or harness code; scripts in `training/`
  expect you to point at your own extracted copy.
- **Adapted official baseline functions.** The morphological feature cascade
  (`submission_v7/detector_core.py`, `online_feats.py`, `online_levels.py`, derived from the
  v6 code) adapts mathematical definitions from the official
  `code/evaluation/baseline.py` — `apparent_log_radius`, `level_image`, `erode_rows`,
  `cone_sphere_kernel`, `cap_profile`, `opening_1d`, `upsample`, `combine_channels` — with the
  same mathematical definitions, rewritten and trimmed for this submission. Attribution:
  Challenge 3.10 participant package (Mohtadin Hashemi, Auburn University, 2026). The package
  did not ship a separate LICENSE file; this attribution is given for provenance and the
  official terms govern those functions.
- **`training/synth_gen.py` and the `synthseq` / ghost strip generators** import the official
  `simulator` package (surfaces, tips, twin) at runtime from the participant package; all
  synthetic scans and strips are generated with it, plus procedural look-alike surfaces
  written by us.

## Datasets referenced by the challenge

- **`afMLevel-data`** (Heath-AFM-Lab), CC BY 4.0 — experimental AFM scans included inside the
  official participant package (validation/test mixes). Not redistributed here.
- **SimuScan** v0.1.0 surfaces and the official analytic surface kinds (`beads`,
  `linear_fibers`, `circular_fibers`, `pores`, `bacteria`, `grating`) — as distributed in the
  official participant package.
- **Public training split** (150 labeled scans) — labels from the public challenge manifest;
  used to train the sequence and classifier modules and for the official pooled-40 clean
  calibration. Not redistributed here.
- **Blind-test data and predictions** — the blind scans, their manifest and our submitted
  `predictions_v7.csv` are not redistributed here. Only the format validation summary and
  checksums are documented (`reports/blind_validation.json`, README §8).

## Our code and models

- **Current runtime (`submission_v7/`)** — original work of Team MoteForge, released under the
  MIT License (see `LICENSE`), except the adapted official functions noted above:
  `detector_v7.py` (entry point `Detector`), `detector_core.py`, `online_feats.py`,
  `online_levels.py`, `online_raw.py`, `online_expert.py`, `faststep.py`, `fast_abrupt.py`,
  `hgb_fast.py`, `export_gbdt.py`, `fusion2.py` + `fusion2_calib.json`, `synthseq/`
  (`features.py`, `stream.py`, `model_numpy.py`, `models/synthseq_mlp.npz`), `ghost.py`,
  `ghost_feats.py` + `ghost_model_synth0.npz`, `classifier2.py` + `classifier2_model.npz`,
  `classifier_features.py`, `classifier.py` + `classifier_hgb.npz` + `classifier_meta.npz` +
  `classifier_v6_synth.npz`, `v6_cls.py` + `v6_cls_model.npz`, `recon_v7.py`,
  `radius_features.py` + `radius_v1_model.npz` + `radius_v2_model.npz`,
  `det_synth_v1/v2/v3_model.npz`, `online_names.npy`, `levels_names.npy`,
  `run_blind_sharded.py`.
- **Training and verification code** — `scripts/verify_results.py`, `demo_quickstart.py`,
  `training/` and `examples/demo_scan_fracture.npz`: original work of Team MoteForge, MIT License.
- **Models (`submission_v7/*.npz`)** — trained during the hackathon on synthetic scans/strips
  generated with the official simulator (including 40% procedural look-alike surfaces we
  wrote) and the public training split, then exported to NumPy arrays for NumPy/SciPy-only
  inference. No pretrained models, no hidden-test labels, no third-party submission code or
  data were used.
- **Earlier v6 build (`legacy_v6/`)** — superseded and kept for history only (joblib/scikit-learn
  models and documents); its numbers are not current results. Original work of Team MoteForge, MIT
  License, except the adapted official baseline functions in `legacy_v6/code_v6/detector.py`.

## Figures

`figures/*` were produced by our report-generation scripts from the public validation
predictions/truth and the held-out synthetic scans; see `figures/README.md`. The synthetic
examples and figures contain no organizer blind data.

## Libraries

- Inference: NumPy/SciPy-only (no PyTorch, no scikit-learn, no joblib at inference time);
  versions used for the reported results: NumPy 2.3.5, SciPy 1.18.1.
- Training only: scikit-learn, pandas, joblib; matplotlib for figures. Testing environment:
  CPython 3.12.10 on Windows 11 x64.
- No code, weights or data from other hackathon entries were copied, imported or benchmarked
  in this repository.

## AI assistance

See the AI-assistance disclosure in `README.md` §10. In short: research, code, model training
scripts, figures and documentation were produced by Team MoteForge (Peter Zhou, Houxi Zhou)
together with AI coding agents under the team's direction; the team members are responsible
for all content.
