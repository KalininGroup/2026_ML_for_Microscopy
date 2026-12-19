# Task 2.8: STEM image to 2D crystal structure

Team: Yuxi Zhang and Zhuoyang Zou, Penn State. Predict the full 2D crystal structure (lattice, atom types,
fractional coordinates) from a 256x256 STEM image of a C2DB material. Dataset:
[knc6/microscopygpt-c2db-stem](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
(3,155 train, 352 test; we train on the train split only).

## Task targets
| Target | Required | Ours (Qwen3-VL-8B wide LoRA) |
|---|---|---|
| MAE of lattice parameter a | below 0.3 | 0.178 (met) |
| RMSD, JARVIS-Leaderboard metric (normalized) | below 0.1 | 0.0593 (met) |
| RMSD in Å, matched structures only (local) | below 0.1 Å | 0.241 Å (not met; 93.5% matched) |

The leaderboard metric is the normalized RMS distance from `StructureMatcher.get_rms_dist`, so the
second row is the one the official benchmark ranks. Read in Å, our matched-structure RMSD is above 0.1.

## Reproduce
Environment: `environment.yml` (conda) or `Dockerfile` (the Docker image has not been built or run by us).

    conda env create -f environment.yml && conda activate stem2struct
    bash run.sh              # rebuild the shipped adapter, predict the 352 test images, score
    TRAIN=1 bash run.sh      # retrain the adapter first (single A100)

`run.sh` writes `out/preds_qwen3vl8b_wide.jsonl`. `leaderboard/make_official.py` converts predictions to the
official `csv.zip` files.

## Leaderboard (test split, 352 structures)
Sorted by RMSD (leaderboard metric, normalized; lower is better). RMSD is averaged over matched
structures only, so read it together with the matched share. These are local scores, computed with
`fewshot/lb_metrics.py`; the official-benchmark entry is described below.

| Method | Matched | RMSD (leaderboard, normalized) | RMSD (Å) | MAE a / b / c (Å) | MSE a / b / c (Å²) | MAE γ (°) | MSE γ (°²) |
|---|---|---|---|---|---|---|---|
| Claude Opus 5.5, 36 examples (API) | 94.0% | 0.0373 | 0.149 | 0.180 / 0.184 / 0.273 | 0.731 / 0.249 / 1.012 | 1.04 | 26.1 |
| Qwen3-VL-8B, wider LoRA | 93.5% | 0.0594 | 0.241 | 0.178 / 0.202 / 0.303 | 0.132 / 0.216 / 0.493 | 1.45 | 38.7 |
| Qwen3-VL-8B, author's LoRA | 87.8% | 0.0656 | 0.266 | 0.199 / 0.254 / 0.363 | 0.099 / 0.270 / 0.607 | 3.01 | 89.5 |
| Claude Opus 5.5, 8 examples (API) | 88.6% | 0.0678 | 0.277 | 0.342 / 0.315 / 0.474 | 1.088 / 0.539 / 1.271 | 2.21 | 59.5 |
| Gemma-4-E4B, author's LoRA | 90.1% | 0.0734 | 0.294 | 0.246 / 0.292 / 0.357 | 0.215 / 0.358 / 0.566 | 1.98 | 59.1 |
| Gemma-4-E4B, wider LoRA | 96.0% | 0.0738 | 0.301 | 0.205 / 0.230 / 0.287 | 0.118 / 0.218 / 0.395 | 1.13 | 28.6 |
| Llama-3.2-11B-Vision, author's LoRA | 81.2% | 0.0759 | 0.308 | 0.428 / 0.470 / 0.509 | 0.616 / 0.828 / 0.998 | 4.46 | 126.2 |
| Qwen3-VL-2B distilled from 8B | 84.4% | 0.0876 | 0.355 | 0.395 / 0.444 / 0.565 | 0.561 / 0.813 / 1.144 | 4.33 | 133.3 |
| Qwen2.5-VL-7B, author's LoRA | 83.5% | 0.0905 | 0.367 | 0.258 / 0.389 / 0.416 | 0.211 / 0.623 / 0.603 | 3.74 | 105.3 |
| Qwen3-VL-2B, author's LoRA | 80.1% | 0.0921 | 0.367 | 0.471 / 0.476 / 0.631 | 0.600 / 0.731 / 1.207 | 3.91 | 115.8 |
| Copy nearest training structure | 24.4% | 0.1982 | 0.837 | 0.625 / 0.727 / 0.981 | 1.076 / 1.581 / 2.184 | 11.37 | 339.0 |

## Official JARVIS-Leaderboard benchmark (c2db STEM)
Scored with the leaderboard's `rebuild.py`. Submitted as pull request #49 to atomgptlab/jarvis_leaderboard, merged into `develop` on 2026-12-18; it shows on the website after `develop` is merged into `main` and the site is redeployed.

| Entry | RMSD | MAE a / b / c (Å) | MAE γ (°) |
|---|---|---|---|
| Qwen3-VL-8B wide LoRA (ours) | 0.0593 | 0.178 / 0.202 / 0.303 | 1.45 |
| MicroscopyGPT Qwen3-VL-8B (existing) | 0.1101 | 0.336 / 0.401 / 0.617 | 4.60 |

## Wider Qwen LoRA
Qwen3-VL-8B, LoRA r=16/alpha=16 on vision, attention and MLP layers, 5 epochs, no retrieval.
Compared with the author's recipe (r=8, language MLP only): RMSD 0.0656 to 0.0594, matched 87.8% to 93.5%.

Rebuild the adapter weights (split to fit GitHub's file size limit):

    cd adapter_qwen3vl8b_wide
    cat adapter_model.safetensors.part* > adapter_model.safetensors
    sha256sum -c adapter_model.sha256

Then run from `ft/`: `python infer_vlm.py --adapter ../adapter_qwen3vl8b_wide --k 0 --out preds.jsonl`
(run `python build_index.py` first).

## Layout
- `fewshot/`: Claude few-shot baseline, scoring scripts, submission folders
- `ft/`: fine-tuning and inference code, wider-LoRA predictions and scores
- `adapter_qwen3vl8b_wide/`: trained adapter
