# Task 2.8 – Claude few-shot baseline

STEM image → 2D crystal structure, using Claude through the API with in-context examples from the **train split only**
(`knc6/microscopygpt-c2db-stem`: 3,155 train / 352 test, 256×256 simulated HAADF images).

## Files
- `fewshot.py` – runs one configuration, writes one JSON line per test image (resumable; rerun to fill any failed items).
- `evaluate.py` – scores one or more result files; also writes `*_scores.json`.
- `pilot_*.jsonl` – 50-image pilot (seed 0); `full_*.jsonl` – all 352 test images.
- API key is read from `~/.anthropic_key` (mode 600); it is never printed or saved here.

## Method
- Prompt = k examples (image + question + true structure text) followed by the target image + question.
- **Retrieval** of examples from train by the chemical formula given in the question, ranked:
  same formula > same reduced formula > same element set > same stoichiometry pattern > shared elements.
  The most similar example is placed last.
- **Controls**: `copy` (no model, output the most similar train structure) and `random` (k random train examples).

## Metrics
- `valid`: a structure could be parsed from the reply.
- `comp_ok`: exact composition and atom count.
- `match`: pymatgen `StructureMatcher()` defaults, `get_rms_dist` not None (rescales volume, so lattice-size errors are forgiven); `rms_norm` = pymatgen's normalized rms over matches.
- `strict`: `StructureMatcher(scale=False).fit`, lattice size must also be right and every atom within tolerance.
- `RMSD`: atomic-position RMS displacement in Å over strict matches (pymatgen rms × (V/n)^(1/3), averaged primitive cell).
- MAE, MSE and median absolute error of a, b, c (Å) and gamma (deg). MSE is sensitive to a few large outliers.
- Split by whether the test formula appears in train (`formula seen`, ~55%) or not (`unseen`).

## Run
```
cd /scratch/ypz5502/hackathon_2.8/fewshot
../venv_api/bin/python fewshot.py --mode retrieval --k 8 --model claude-opus-5-5 --out full_opus_k8.jsonl
../venv/bin/python evaluate.py full_copy.jsonl full_sonnet_k8.jsonl full_opus_k8.jsonl
```
`venv_api` = API client only (fast to install); `venv` = also pymatgen for scoring.
