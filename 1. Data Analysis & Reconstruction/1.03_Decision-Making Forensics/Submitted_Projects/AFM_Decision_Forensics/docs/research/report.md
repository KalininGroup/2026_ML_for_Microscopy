# Deciphering the decision logic of GPT microscopy agents

Microscopy Hackathon 3, Challenge 1.3 (Decision-Making Forensics).

## Abstract

Three GPT agents each chose 100 times among 20 random 20×20 crops of a piezoresponse force microscopy (PFM) scan of a ferroelectric film. We modelled each agent's choices with a softmax choice model over interpretable patch features and evaluated it by nested cross-validation.

The three runs follow **three different objectives**: one shared model predicts 15 % of their choices, against 38 % with one model per run.

| Agent | Objective | Top-1 | Top-3 |
|---|---|---|---|
| GPT 0 | single, clean domain walls | 35 % | 60 % |
| GPT 1 | calm, medium-grey domain interiors | 29 % | 57 % |
| GPT 2 | regular, preferably vertical stripe domains | 49 % | 80 % |

Random choice gives 5 % top-1 and 15 % top-3. A blend with a convolutional network raises GPT 0 to 45 %.

The method recovers the hidden rules of six of seven simulated agents (78–98 %). A channel the agents never saw (PFM phase) confirms the physical reading: GPT 0's picks lie on polarization boundaries, and GPT 2's lie deep inside single domains.

## 1. Data

**The scan.** `scan_main_0000.ibw` is a 5 × 5 µm DART-PFM scan, 256 × 256 px (≈ 19.5 nm/px), with six channels. The agents saw the Amplitude2 channel, min–max normalized; a patch spans ≈ 0.4 µm. Two features of the scan matter here:
- Phase shows two states 180° apart (up/down ferroelectric domains), separated by walls that appear as thin dark lines in amplitude.
- Fine stripes with a period of ≈ 100 nm, in two orthogonal orientations, lie inside single-polarity regions and are faintly visible in height. This is consistent with ferroelastic a/c twin domains in a tetragonal film (e.g. PZT/PbTiO₃). No sample name is stored in the file.

**The traces.** There are 3 GPT traces and 7 simulated traces, each with 100 steps × 20 candidates. Three facts about the candidates shape the analysis:
- Every candidate is an exact crop of the agent image, so all 20,000 could be located, which also gives access to the unseen channels.
- Candidates are drawn uniformly at random, independent of earlier picks.
- GPT 0, GPT 1 and all simulated traces were shown identical candidates in identical order; GPT 2 got its own draw.

## 2. Methods

**Features.** All features are computed only from the patch the agent saw.

| Group | Features |
|---|---|
| Walls (thin, deep dark lines: Sato ridge filter, σ = 1 px, plus brightness < 35 % of local background) | `wall_center_dist`, `wall_segments`, `junctions`, `background_texture` (texture away from walls), `wall_detail_share` (share of fine detail lying on walls) |
| Texture | `coarse_std`, `fine_std`, `local_contrast_cv` (unevenness of contrast over 16 tiles) |
| Order and direction | `periodicity` (strongest spectral peak), `anisotropy`, `vertical_structure`, `diagonal_structure` (structure tensor) |
| Composition and brightness | `n_regions`, `boundary_at_border`, `mean` |
| Preferred values | standardized squares of six features |

**Model.** A conditional logit: P(pick *i*) = exp(w·xᵢ) / Σⱼ exp(w·xⱼ), with z-scored features and an L2 penalty.
- The *full model* uses all 21 terms.
- The *compact formula* keeps the terms that forward selection finds add ≥ 0.01 nats per step.

**Evaluation.**
- 5-fold cross-validation over steps, × 3 repeats. The penalty, and for the compact formula the terms, are chosen inside each training fold, so no choice ever sees its test steps.
- Metrics: top-1, top-3, mean rank, log-likelihood, with 95 % bootstrap intervals over steps.
- Yardsticks: the best single feature, gradient boosting, and a small CNN choice model on raw pixels.

**Interpretation.**
- Weights are tested against 200 random agents choosing among the same candidates (permutation test).
- Sparse features need at least 5 informative picks.
- Importance is the drop-one loss in cross-validated likelihood; stability is selection frequency over folds and 40 bootstrap resamples.
- The simulated agents serve as ground truth for the method.

## 3. Results

### 3.1 Three different agents
- On identical candidate sets, GPT 0 and GPT 1 pick the same patch in 1 of 100 steps (random: 5).
- GPT 0's model predicts GPT 1 at 2 % and GPT 2 at 0 %.
- A model pooled over all three runs predicts 15 % of choices, against 38 % with one model per run.

### 3.2 Prediction accuracy (top-1 on unseen steps; random 5 %)

| | Best single feature | Compact formula | Full model | CNN (pixels) | Blend (full + CNN) |
|---|---|---|---|---|---|
| GPT 0 | 16 % | 31 % | **35 %** [26–44] | 40 % | **45 %** |
| GPT 1 | 18 % | 29 % | **29 %** [22–37] | 24 % | 26 % |
| GPT 2 | 33 % | 45 % | **49 %** [40–58] | 45 % | 46 % |

- **Top-3** (full model): 60 / 57 / 80 %.
- **Mean rank** of the actual pick (compact formula): 4.4 / 4.7 / 3.2 out of 20.
- **Null run:** random agents put through the whole pipeline score 4.6 %.

### 3.3 Reward functions (compact formulas; z = standardized feature, q = standardized square)

**GPT 0:** R = 1.87 z(wall_detail_share) − 0.79 z(anisotropy) − 0.72 z(wall_segments) + 0.76 z(vertical_structure) + 0.22 z(junctions) − 0.33 q(anisotropy)

**GPT 1:** R = −1.08 z(background_texture) + 0.88 z(mean) − 0.46 q(mean) + 0.79 z(boundary_at_border) + 0.67 q(background_texture) + 0.45 z(coarse_std) + 0.43 z(local_contrast_cv) + 0.37 z(periodicity) + 0.23 z(diagonal_structure) + 0.20 z(vertical_structure)
- The two `mean` terms peak at a preferred brightness of 0.52.

**GPT 2:** R = −0.93 z(local_contrast_cv) + 0.62 z(boundary_at_border) + 0.48 z(periodicity) − 0.64 z(coarse_std) + 0.66 q(coarse_std) + 0.40 q(local_contrast_cv) + 0.30 q(mean) + 0.36 z(vertical_structure)

**Stability.** The core terms are selected in 98–100 % of bootstrap resamples, and they survive halving or doubling the selection threshold:
- GPT 0: `wall_detail_share`, `wall_segments`, `anisotropy`, `vertical_structure`
- GPT 1: `mean` with its preferred value, `boundary_at_border`, background texture
- GPT 2: `local_contrast_cv`

**Base rates** (share of picks with the property, against share of candidates):

| | Wall | Wall through the centre | Junction | Stripes | Straddles a polarization boundary |
|---|---|---|---|---|---|
| GPT 0 | 91 / 60 % | 60 / 30 % | 20 / 3 % | — | 94 / 51 % |
| GPT 1 | 41 / 60 % | — | — | — | 29 / 51 % |
| GPT 2 | 19 / 63 % | — | — | 65 / 21 % | — |

### 3.4 Validation on simulated agents
The compact formula recovers each hidden rule as a dominant single term:

| Simulated agent | Recovered rule | Top-1 |
|---|---|---|
| sim 0 | brightest | 98 % |
| sim 1 | darkest | 98 % |
| sim 2 | flattest | 91 % |
| sim 3 | structure through the centre | 55 % (top-3 89 %) |
| sim 4 | vertical structures | 79 % |
| sim 5 | horizontal structures | 85 % |
| sim 6 | even texture (GPT 2-like) | 52 % |

The direction features were introduced to explain GPT 2's misses, yet they also decoded sims 4 and 5 (53 → 79 %, 41 → 85 %). This suggests the features generalize beyond the agent they were designed for.

### 3.5 Physical evidence from the unseen phase channel
The median distance from the patch centre to the nearest polarization boundary is:
- **GPT 0:** 2.8 px (≈ 55 nm), against 6.1 px for candidates; 54 % of its picks lie within 3 px of a boundary (candidates: 30 %).
- **GPT 1:** 9.8 px.
- **GPT 2:** 14.1 px (≈ 275 nm); 46 % of its picks lie more than 15 px inside a single domain (candidates: 16 %).

GPT 0's walls are therefore ferroelectric domain walls, and GPT 2's stripes are not polarization alternations.

### 3.6 Robustness and controls
- **No artefacts of the setup:**
  - No drift: steps 1–50 predict steps 51–100 as well as random halves do (weight correlation 0.72–0.86).
  - No effect of list position or of location on the scan.
  - Revisiting earlier spots is explained by taste: memoryless simulated agents revisit more.
- **Robust to analysis choices:**
  - Accuracy moves by ± 2–4 points across fold splits.
  - GPT 0 stays at 31–36 % when the wall-detector thresholds are varied.
  - Gradient boosting on the same features doesn't beat the linear model.
- **The formula captures most of what a CNN learns:** the 21 terms explain 78–84 % of the CNN's scores across all windows of the scan.

## 4. What we tried

| Step | Idea | Outcome (top-1, GPT 0 / 1 / 2) |
|---|---|---|
| 1 | 9 generic texture/wall features, one formula per run | 26 / 25 / 41 % |
| 2 | Review of misses → stripe direction, texture evenness | GPT 2 → 49 %; sims 4/5 decoded |
| 3 | CNN-wins galleries → wall shape (`wall_segments`, `background_texture`, `wall_detail_share`) | GPT 0 28 → 34 % |
| 4 | Squared terms (preferred medium values) | GPT 1 22 → 29 % |
| 5 | Nested term selection (compact) vs one shared vocabulary (full) | 31 / 29 / 45 % vs 35 / 29 / 49 % |
| 6 | Blend of full model and CNN | GPT 0 45 % |

**No gain, kept as negative results:**
- a brightness-independent wall detector (it also marks dark stripe texture);
- auto-contrasted patch view (display mode undetermined);
- "pick the typical candidate";
- `grain`, `longest_wall`, `wall_spans`;
- centre and split features for sim 3;
- list-position, history and location terms;
- a two-objective mixture (for GPT 1 only suggestive: a second objective of regular stripes in ~27 % of steps, not significant);
- an exemplar model ("resembles earlier picks": 20 / 18 / 39 % in feature space, chance in pixels).

## 5. Discussion

The agents' preferences match three classic PFM targets:
- **GPT 0** acts as if instructed to study domain walls. It wants one well-defined wall and avoids tangles and stripes.
- **GPT 1** acts as if instructed to measure representative, defect-free material.
- **GPT 2** acts as if instructed to find ordered (ferroelastic) stripe domains.

**Why top-1 accuracy is limited.** Each step offers several patches of the kind an agent likes: the effective number of plausible candidates is 7.6 / 9.8 / 5.6 for the GPT runs, against 1.3–2.1 for the rule-based simulated agents. The model is well calibrated (observed vs expected top-1: 35/39, 29/32, 49/48 %), so the remaining error mostly reflects soft choices among near-equivalent options, not a missed rule. Only 4–11 % of the choices look like pure lapses.

## 6. Limitations
- Around 100 decisions per run give intervals of about ±8 points.
- The features were designed after inspecting the decisions; nested cross-validation keeps the tuning honest but cannot undo that.
- The wall detector is heuristic.
- The CNN still sees a cue the formula misses for GPT 0: long walls crossing the patch.
- The prompts and the way patches were displayed to GPT are unknown, so the objectives are inferred from behaviour.

## 7. Reproducibility
- `python -m src.pipelines.run_all` regenerates every result (CPU, ≈ 40 min); `python -m pytest tests` runs the tests.
- Figures and tables: `results/final/`; the walkthrough: `notebooks/solution.ipynb`.
- Prediction on new traces: `python -m src.tools.predict trace.pkl --agent gpt_decision_trace_0`.
