# Microscopy Hackathon 3 — Decision-Making Forensics

Project for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (Challenge **1.3: Decision-Making Forensics** / *Deciphering the Decision Logic of an AI Agent*, Kamyar Barakati, UTK).

## Project Overview

Autonomous microscopy systems must decide where to measure next. In this challenge, an LLM (GPT) acts as an autonomous microscopy agent: at each decision step, it is presented with **20 candidate image patches** extracted from an Atomic Force Microscopy (AFM) scan and selects one as the next measurement location.

The core challenge is to **reverse-engineer the agent's hidden decision-making objective** from its recorded decision traces—discovering **what** patch characteristics the agent values, **why** it prefers certain patches over others, and **whether** the inferred preference model can accurately predict selections on unseen candidate sets (random baseline: **5%**).

> **Ultimate goal:** Not merely to predict the agent's choices, but to uncover and scientifically interpret the underlying objective driving them.

## Key Objectives & Deliverables

1. **Objective Discovery:** Identify the visual or quantitative image features that make a candidate patch valuable to the agent.
2. **Interpretable Reward Model:** Formulate an interpretable mathematical or computational reward function approximating the agent's preference logic.
3. **Decision Prediction:** Predict the agent's selections on held-out/unseen candidate sets using only information available prior to each decision.
4. **Evaluation & Visualization:** Report quantitative prediction accuracy against the 5% random baseline and visualize actual vs. predicted selections.
5. **Scientific Interpretation:** Explain the discovered preferences, supporting evidence, and limitations in reproducible code/notebooks.

## Repository Structure

- `task/` — Challenge instructions and starter code:
  - `1.3_README.md` — Challenge brief, inputs, expected outputs, and [challenge repository link](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.4_Decision-making%20forensic).
  - `Introduction.md` — Detailed scientific motivation, dataset schema, problem formulation, evaluation criteria, and deliverables.
  - `llm_decision_making.ipynb` — Starter Jupyter notebook for loading `.ibw`/`.pkl` data, visualizing AFM scans and decision traces, defining a candidate `reward(patch)` function, and benchmarking prediction accuracy.
- `dataset/` — Local challenge data (no GPT API calls required):
  - `scan_main_0000.ibw` — Multi-channel DART/PFM AFM scan (`256 × 256 × 6` `float32`).
  - `gpt_decision_trace_0.pkl` – `gpt_decision_trace_2.pkl` — Three recorded GPT decision traces (100 steps each, 20 candidate `20 × 20` patches per step).
  - `simulated_decision_trace_0.pkl` – `simulated_decision_trace_6.pkl` — Seven simulated decision traces with undisclosed objectives (100 steps each, 20 candidate `20 × 20` patches per step).
- `docs/research/report.md` — the research report (methods, results, what we tried, discussion); `notebooks/solution.ipynb` — the same story with live code and figures; `results/final/` — final results and figures; `results/experiments/` — supporting experiments; `src/` — all code; `tests/` — tests.

## Results

The three GPT runs behave as **three different agents**: on identical options they almost never agree, and each one's formula predicts the others at chance. We fitted one interpretable reward formula per run (a softmax choice model over patch features).

| Run | What it prefers | Top-1 on unseen decisions | Top-3 |
|---|---|---|---|
| GPT 0 | one clean domain wall carrying most of the patch's detail; few walls; no regular stripes | **35 %** | 60 % |
| GPT 1 | calm, medium-grey domain interiors; edges only at the patch border | **29 %** | 57 % |
| GPT 2 | even, periodic (preferably vertical) stripe domains filling the patch | **49 %** | 80 % |

Random guessing scores 5 % (top-3: 15 %). Accuracy is nested-cross-validated: all tuning happens inside the training folds. The same method recovers the hidden rules of the simulated agents: brightest, darkest, flattest, structure in the centre, vertical, horizontal, even texture. Details: `docs/research/report.md`.

## Deliverables

| Expected by the challenge | Where |
|---|---|
| Discovered objective + scientific interpretation | report §3, §5; `notebooks/solution.ipynb` |
| Interpretable reward function | report §3.3 (explicit formulas); `results/final/formulas.csv`, `full_model_weights.csv`, `formulas_gpt.png` |
| Relevant features and their contributions | report §2 (features); importance and significance in `results/final/summary.md`; `explain_gpt_*.png` |
| Prediction on unseen candidate sets | nested-CV accuracy in `results/final/accuracy.png`; saved models with `python -m src.tools.predict` |
| Accuracy vs the 5 % baseline | `results/final/summary.md`, `accuracy.png` |
| Actual vs predicted visualizations | `results/final/predictions_gpt_*.png`, `reward_maps_gpt.png`, `prototypes_gpt.png`, `summary_figure.png` |
| Methods, what we tried, limitations | report §2, §4, §6 |
| Reproducible code | `src/`, `python -m src.pipelines.run_all`, `python -m pytest tests` |

## Reproduce

Python environment: `requirements.txt`. CPU is enough; the CNN yardstick's scores are cached in `results/cache/`.

One command regenerates everything (about 40 min on CPU):

```
python -m src.pipelines.run_all
```

Or step by step:

```
python -m src.visualization.previews.patch_stats   # feature table + data previews (≈ 1 min)
python -m src.data.window_grid                         # features of every window, for reward maps (≈ 3 min)
python -m src.pipelines.final_analysis                      # final protocol → results/final/ (≈ 15 min)
python -m src.visualization.figures.explain_step                        # per-decision explanations
python -m pytest tests                            # tests of the core computations
```

## Predict on new decision traces

Saved reward models (`results/final/models/*.json`, full and compact, one per run) score raw 20×20 patches:

```
python -m src.tools.predict --export                                              # (re)fit and save the models
python -m src.tools.predict new_trace.pkl --agent gpt_decision_trace_0 --kind full
```

This prints the predicted candidate and its probability for each step, and the accuracy if the trace contains `selected_candidate`. Patches must be on the organizers' scale: crops of the min–max normalized Amplitude2 image.

For the GPT runs, `--blend` adds the saved CNN scorers (`python -m src.models.cnn_model`, CPU). The blend averages reward-model and CNN probabilities 50/50 and is the best predictor for GPT 0 (45 % cross-validated).
