#!/bin/bash
# Reproduce the prediction file (needs a Claude API key in ~/.anthropic_key).
# In-context examples come from the train split only; 36 examples per test image,
# ranked by formula similarity (same formula > same reduced formula > same elements >
# same stoichiometry pattern > shared elements), most similar last.
pip install anthropic datasets pymatgen
python fewshot.py --mode retrieval --k 36 --model claude-opus-5-5 --workers 4 --out full_opus_k36.jsonl
python make_submission.py full_opus_k36.jsonl full_opus_k8.jsonl --name claude_opus_fewshot_k36
