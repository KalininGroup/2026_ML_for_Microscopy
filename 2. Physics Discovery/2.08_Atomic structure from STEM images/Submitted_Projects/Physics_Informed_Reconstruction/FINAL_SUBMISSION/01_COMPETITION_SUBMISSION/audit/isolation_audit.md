# Independent_Test_Evaluation isolation audit (2026-12-17, machine time -06:00)

- frozen_model/ is a byte-for-byte copy of Final_Competition_Frozen (SHA256SUMS verified; LightGBM 2209 booster identical,
  sha256 be8e8826...). This directory performs no training, candidate optimisation, hyperparameter tuning or model selection.
- Inputs for inference: data/official_hf_c2db_stem/test_inputs/manifest.json with only id, question, image, image_sha256;
  infer_2209.py rejects any other field. The reduced formula is parsed from the official question text.
- Official test answers: the only copy of the HF test parquet (sha256 201cf764...) sits in eval_only/, read-only.
  Inference and training code never reference eval_only/. answer/messages columns have not been read.
- Truth will only be read by scoring/evaluate.py score --confirmed, after explicit confirmation that the competition
  permits local final evaluation. Results will be aggregate-only in reports/; no truth or per-sample truth goes to any
  training directory, GitHub, or feature design.
- No test result will be used to change models, features, candidate rules, thresholds or model choice. Further R&D uses
  Training-internal OOF only.
