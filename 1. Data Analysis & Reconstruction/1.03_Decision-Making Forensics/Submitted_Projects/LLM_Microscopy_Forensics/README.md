# Challenge 1.3 - Decision-Making Forensics

## Understanding GPT's microscopy decisions through interpretable preference learning and SHAP

**Team:** BearTrace
**Contributors:** Sri Manjusha Tella and Joseph Yu  
**Challenge:** 2026 ML for Microscopy - 1.3 Decision-Making Forensics

### Overview

Autonomous microscopy agents must decide which region of a sample to investigate next. A recorded choice reveals **what** the agent selected, but not **why** it selected it.

Our objective is to infer a mathematical reward function that approximates GPT's preferences for microscopy image patches, identify the image characteristics associated with those choices, and predict subsequent decisions. Rather than retraining GPT or treating this as an ordinary image classification problem, we learn from its observed choices among competing candidates.

We combine interpretable conditional choice modeling, image feature engineering, nonlinear ranking approaches, and SHAP (SHapley Additive exPlanations). Our results suggest that the recorded GPT traces exhibit different preferences, rather than a single universal image-based objective.

### Key results

| Finding | Result |
| --- | --- |
| Uniform random top-1 baseline (20 candidates) | 5.00% |
| Best overall image-only predictor, 90 later GPT decisions | **38.89% (35/90)** |
| Interpretable 48-feature linear reward, same 90 decisions | **37.78% (34/90)** |
| Linear reward on 26 strict exact-novel decisions | **53.85% (14/26)** |
| Linear reward top-3, same strict subset | **76.92% (20/26)** |
| GPT 0 and GPT 1 agreement on 100 identical ordered candidate sets | 1% |

The best overall predictor achieved approximately **7.8 times the random top-1 accuracy**. The linear reward is our primary scientific interpretation model because its feature contributions are transparent.

**Evaluation scope:** These results describe later decisions within three known GPT traces. The 26-decision subset is part of the 90-decision test partition, not an independent test set. The project is exploratory; the same test partition was examined across successive methodological extensions.

## 1. Challenge and dataset

The organizers supplied an original atomic force microscopy (AFM) image, recorded GPT decision traces, and simulated traces with undisclosed objectives.

At each step, the agent sees 20 candidate image patches and chooses exactly one. The recorded decision contains:

| Field | Meaning | Role in our analysis |
| --- | --- | --- |
| `patches` | All 20 candidate microscopy patches | Image-only predictors |
| `selected_candidate` | Index of the actual choice | Training label and evaluation target |
| `selected_patch` | Recorded chosen patch | Consistency check and visualization |
| `position` | Location of the selected patch | Context only; not used as a predictor |
| `score` | Recorded score, where available | Not used as a predictor |

The final executed analysis validated the following dataset:

| Source | Traces | Decisions | Candidate patch occurrences |
| --- | ---: | ---: | ---: |
| GPT | 3 | 300 | 6,000 |
| Simulated | 7 | 700 | 14,000 |
| **Total** | **10** | **1,000** | **20,000** |

Exact-content hashing identified **3,865 unique patch contents** among the 20,000 occurrences. The distinction between occurrences and unique contents is important because candidates can recur across different decisions and traces.

Simulated traces were analyzed independently as a methodological comparison, not pooled into GPT model training. Their true reward functions were unknown.

**Original challenge:** [KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy). The supplied challenge description is preserved in [1.3_README.md](1.3_README.md), with further background in [Introduction.md](Introduction.md).

**Dataset:** [Organizer-provided data folder](https://drive.google.com/drive/folders/16W7cHBUQkrmhtqxD47n8h-u4enUifmn6?usp=sharing).

## 2. End-to-end workflow

```mermaid
flowchart TD
    A[Recorded decisions and AFM patches] --> B[Data inventory and integrity validation]
    B --> C[Extract 12 initial image descriptors]
    C --> D[Leave-one-GPT-trace-out models and SHAP]
    D --> E[Detect strategy heterogeneity and poor cross-trace transfer]
    E --> F[Train separate rewards on earlier decisions]
    F --> G[Expand to 48 image descriptors and 144 relative inputs]
    G --> H[Time-ordered validation and model selection]
    H --> I[Refit using earlier 70 decisions per trace]
    I --> J[Predict final 30 decisions per trace]
    J --> K[Exact-novelty audit, accuracy, SHAP and case studies]
    K --> L[Explore 73 descriptors, nonlinear rewards and earlier-choice history]
    L --> M[Retain selected linear and boosted reference models]
```

### Step 1 - Data understanding and validation

We inspected the available input files and recorded SHA-256 fingerprints for reproducibility. We verified candidate counts, valid selected indices, image shapes, finite numerical values and consistency between recorded selections and candidate patches.

We generated candidate-set visualizations and audited duplicate patch content using exact-value hashes. Exact matching does not detect near-duplicates or spatial overlap.

### Steps 2–3 - Extract interpretable image features

Each candidate patch is a two-dimensional numerical image. We transform its pixel values into quantitative image descriptors that can be interpreted without requiring a deep image encoder.

| Feature family | Representative descriptors | Interpretation |
| --- | --- | --- |
| Intensity and contrast | Mean, median, standard deviation, robust percentile range, skewness | Intensity level, variation and distribution |
| Gradients and edges | Mean and standard deviation of gradient magnitude, edge fraction, Laplacian RMS | Strength, frequency and variation of local image transitions |
| Information and texture | Histogram entropy, gray-level co-occurrence (GLCM), local binary patterns (LBP) | Local intensity organization and repeated texture |
| Orientation and frequency | Anisotropy, high-frequency Fourier energy, histogram of oriented gradients (HOG) | Directionality and spatial detail |
| Spatial distribution and scale | Center–border difference, asymmetry, bright/dark fractions, Gaussian-filtered responses | Where image characteristics occur and at what spatial scales |

Initially, we computed 12 label-free features for every candidate. In Step 14, we added 36 texture, orientation and spatial descriptors, yielding **48 total image descriptors**.

For relative models, we also calculated each descriptor's rank and standardized value among the 20 candidates in the current set:

- 48 raw descriptors;
- 48 within-set ranks;
- 48 within-set standardized values.

This produced **144 inputs** for the selected gradient-boosted model. These calculations use the presented candidates, not the choice label. Feature values describe image properties; they are not direct calibrated measurements of physical roughness or material composition.

### Steps 4–6 - Baselines and mathematical reward learning

The primary interpretable model is L2-regularized conditional logistic regression, also called a conditional softmax choice model.

Let $x_{ij}$ represent the feature vector for candidate $j$ in decision $i$, and let $z_{ij}$ be the same vector after standardization using training candidates only. For a fitted weight vector $w$, the candidate reward and choice probability are:

$$
R_{ij}=w^Tz_{ij}
$$

$$
P(y_i=j\mid X_i)=\frac{\exp(R_{ij})}{\sum_{k=1}^{20}\exp(R_{ik})}
$$

We estimate the weights by minimizing the regularized negative log-likelihood of the observed choices:

$$
\mathcal{L}(w)=\frac{1}{N}\sum_{i=1}^{N}
\left[\log\sum_{j=1}^{20}\exp(R_{ij})-R_{i,y_i}\right]
+\frac{\lambda}{2}\lVert w\rVert_2^2.
$$

Here $N$ is the number of training decisions and $y_i$ is the selected candidate. A positive coefficient raises the modeled reward as the standardized feature increases, holding the others fixed; a negative coefficient lowers it. Candidate-set normalization makes the model explicitly sensitive to competing alternatives. The predicted choice is the candidate with the maximum reward.

We compared this approach with:

- Analytic uniform random selection.
- Mean-intensity ranking from the starter approach.
- Candidate-index frequency estimated from training choices only.
- A training-selected single-feature ranking.
- Random Forest, Extra Trees and histogram-based Gradient Boosting.
- Pairwise boosted ranking and validation-selected rank ensembles.

The tree-based classifiers use candidate-level selected/unselected targets. Their scores rank the candidates; they should not be interpreted as calibrated conditional choice probabilities.

### Steps 7–9 - Explain the predictions with SHAP

For the linear conditional reward, we calculated exact interventional linear SHAP contributions relative to a training-derived background:

$$
\phi_k=w_k\left(z_k-E[Z_k]\right),
\qquad
R(z)=E[R(Z)]+\sum_k\phi_k.
$$

SHAP separates the modeled reward into feature contributions. Positive and negative contributions raise or lower the reward relative to the chosen background. Global importance uses mean absolute SHAP values; local explanations compare feature contributions for GPT's actual selection and the model's highest-scoring alternative.

Tree SHAP was used for the nonlinear reference models where supported: the positive-class score of the random forest and the raw model score of the selected boosted classifier. Additivity was verified numerically for the explained samples. For representations with raw and relative variants of the same descriptor, attributions were grouped by the underlying image characteristic.

We generated candidate grids, actual-versus-predicted examples, coefficient plots, global importance plots, and local contrast plots for both correct and incorrect predictions.

**SHAP explains our surrogate models, not GPT's internal reasoning.** It cannot establish causal relationships, recover a unique hidden objective, or prove that GPT explicitly calculates the same image features.

### Steps 10–12 - Ablation, simulations and initial evaluation

We removed individual features and refit the initial linear models to investigate sensitivity. Ablations were descriptive, not a method for choosing features using test performance.

We also evaluated each simulated trace using the first 70 decisions for training and the final 30 for testing. The initial conditional linear model achieved 40–90% top-1 accuracy across the seven simulated strategies, suggesting that the approach can identify some consistent choice patterns. Because the simulation objectives are undisclosed, these results do not establish ground-truth reward recovery.

Our initial GPT evaluation trained on two complete traces and tested on the remaining trace, rotating over all three. This experiment performed poorly:

| Initial leave-one-GPT-trace-out evaluation (300 decisions) | Top-1 | Top-3 |
| --- | ---: | ---: |
| Uniform random expectation | 5.00% | 15.00% |
| Mean intensity | 9.33% | 25.67% |
| Candidate-order baseline | 5.67% | 19.00% |
| Conditional linear, 12 features | 2.00% | 5.00% |
| Random Forest, 12 features | 1.67% | 4.67% |
| Train-selected single feature | 0.67% | 6.67% |

This negative result motivated a closer examination of whether the three traces actually exhibit the same preferences. It remains important evidence that our models do not establish reliable transfer to entirely unseen GPT traces.

### Step 13 - Detect strategy heterogeneity and learn trace-specific rewards

GPT traces 0 and 1 received 100 identical ordered candidate sets at corresponding decision steps, but selected the same patch only once. GPT trace 2 did not contain an exact matching full set with those two traces.

We compared observed feature ranks of selected patches, fitted separate and shared rewards, included an equal-training-budget shared linear control, and examined cross-trace transfer. These experiments indicated that the traces exhibit different observed choice patterns.

We therefore investigated a second evaluation question: **Can earlier choices from a known trace predict its later choices?**

For each trace, the first 70 decisions were used for training and the final 30 for testing. Training sets from different traces were not pooled for the trace-specific models. The original 12-feature trace-specific conditional linear model achieved 26.67% top-1 accuracy; the trace-specific Random Forest achieved 32.22% on these same 90 later decisions.

### Step 14 - Enhance features and ranking with chronological validation

We expanded the image features from 12 to 48, constructed the 144-input relative representation, and compared the candidate ranking approaches.

For each trace, the model-selection protocol was:

| Partition per trace | Decisions | Role |
| --- | ---: | --- |
| Earliest | 50 | Initial fitting |
| Next | 20 | Chronological validation and configuration selection |
| Latest | 30 | Held-out later-decision evaluation |

After validation, selected configurations were refit on the first 70 decisions per trace and applied to the final 30. Thus the final evaluation comprised 210 earlier and 90 later GPT decisions, with three separately trained models per chosen configuration.

We retained two complementary models:
- **Primary scientific reward:** advanced conditional logistic regression using 48 descriptors.
- **Best overall predictor:** histogram-based Gradient Boosting using the 144-input relative representation.

The globally selected boosted configuration was shared across traces, but its fitted models were trace-specific.

### Step 15 - Investigate additional spatial morphology and nonlinear rewards

We tested a spatial representation of **73 total descriptors**: the 48 advanced descriptors plus 23 regional, spatial-frequency and orientation descriptors and two within-set dissimilarity measures. A 219-input relative representation was also examined.

We investigated piecewise-linear additive rewards, spatial linear models, spatial boosted models, and a history-augmented additive reward. The history representation measured descriptor-space distance to patches selected during eligible earlier training decisions (last, nearest and mean of the last five). No held-out choices were used as history.

Using rolling validation within the earlier 70 decisions, the expanded alternatives did not exceed the selected reference models in pooled top-1 accuracy. We retained the Step 14 models. The history model is reported separately because it uses earlier observed choices as additional input rather than only the current candidate images.

## 3. Final evaluation

Top-1 accuracy measures exact agreement with the observed selection. Top-3 accuracy measures whether the observed selection appears among the three highest-scoring candidates. Mean reciprocal rank (MRR) averages the reciprocal rank of the observed choice.

With 20 alternatives, uniform random top-1 and top-3 expectations are 5% and 15%, respectively.

### All later GPT decisions and the strict exact-novel subset

| Approach | Top-1 (90) | Top-3 (90) | MRR (90) | Top-1 (26) | Top-3 (26) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform random | 5.00% | 15.00% | 0.180 | 5.00% | 15.00% |
| Mean-intensity baseline | 14.44% | 30.00% | 0.289 | 3.85% | 7.69% |
| Shared conditional linear (12 features) | 17.78% | 32.22% | 0.316 | 19.23% | 30.77% |
| Trace-specific linear (12 features) | 26.67% | 52.22% | 0.452 | 26.92% | 57.69% |
| Trace-specific Random Forest (12 features) | 32.22% | 60.00% | 0.498 | 30.77% | 53.85% |
| Validation rank ensemble | 35.56% | 58.89% | 0.528 | 38.46% | 57.69% |
| Enhanced trace-tuned models | 36.67% | 62.22% | 0.533 | 42.31% | 57.69% |
| **Enhanced linear reward (48 features)** | **37.78%** | **62.22%** | 0.537 | **53.85%** | **76.92%** |
| **Enhanced boosted predictor (144 inputs)** | **38.89%** | 60.00% | **0.539** | 42.31% | 53.85% |
| History additive reward (separate analysis) | 28.89% | 64.44% | 0.495 | 38.46% | 69.23% |

The boosted predictor recovered 35 of 90 actual choices. The linear reward recovered 34 of 90, just one fewer, and achieved strong descriptive performance on the strict subset. The history model improved overall top-3 relative to the two retained models but had lower overall top-1 and MRR.

### What does “unseen” mean here?

- All 90 later decisions had complete candidate-set contents not previously observed among the pooled earlier training sets.
- In 26 of those 90 decisions (8, 8 and 10 respectively by GPT trace), none of the 20 individual patches exactly matched a candidate patch in the pooled earlier GPT training data.
- We evaluated all models on the same decision IDs and retained the same strict subset across comparisons.

This is an exact-content novelty audit, not a spatial holdout, near-duplicate audit, or independent AFM scan evaluation. The initial whole-trace holdout and later known-trace evaluation answer different research questions and should not be treated as a directly comparable improvement on one test protocol.

## 4. Scientific insights: What did the agent appear to value?

We compared the observed selections' relative feature ranks with the learned linear reward's mean absolute SHAP values. The relative ranks are scaled from 0 to 1 within each candidate set; the random expectation is 0.5. The rankings below describe the recorded choices, while SHAP describes the fitted surrogate.

| Trace | Example directly observed preference | Leading linear SHAP feature (mean absolute attribution) |
| --- | --- | --- |
| GPT 0 | Greater gradient variation (mean rank 0.727) | Bright fraction (0.522) |
| GPT 1 | Lower mean gradient (mean rank 0.285) | Dark fraction (0.366) |
| GPT 2 | Greater edge fraction (mean rank 0.856) | GLCM correlation (0.368) |

These observations indicate differences in how selections relate to intensity organization, edges and texture. They do not establish a single universal GPT preference or prove that the model's highest-importance feature is positively preferred: mean absolute SHAP measures attribution magnitude, not direction.

In an illustrative incorrect prediction for GPT 0, the actual selected patch was index 19 and the linear model predicted index 17 (zero-based). Local feature contributions showed that gradient variation favored the predicted patch, while dark fraction favored the actual selection. The combined reward ranked the wrong patch higher. Examining these errors is useful because it reveals where the learned preferences disagree with observed choices.

## 5. Outputs and visualizations

Running the final notebook generates tables and figures under `outputs_shap_forensics/`. Key artifacts include:

| Output (relative to output directory) | Purpose |
| --- | --- |
| `tables/01_input_file_inventory.csv` | Input inventory and fingerprints |
| `tables/02_decision_integrity.csv` | Data validation |
| `tables/10_conditional_reward_weights.csv` | Initial fitted reward coefficients |
| `figures/03_gpt_heldout_accuracy.png` | Initial whole-trace holdout evaluation |
| `figures/13_simulated_strategy_weights.png` | Comparison of simulated preferences |
| `step13_strategy_analysis/figures/13A_matched_candidate_sets_agreement.png` | Identical candidate sets and selection agreement |
| `step13_strategy_analysis/figures/13B_observed_preference_heatmap.png` | Direct observed feature preferences |
| `step13_strategy_analysis/figures/13D_cross_trace_transfer_heatmap.png` | Cross-trace transfer |
| `step14_enhanced_ranking/tables/14E_comparison_by_cohort.csv` | Final ranking metrics by novelty cohort |
| `step14_enhanced_ranking/figures/14E_heldout_accuracy.png` | Enhanced model evaluation |
| `step14_enhanced_ranking/figures/14F_enhanced_linear_SHAP.png` | Linear feature attribution |
| `step14_enhanced_ranking/figures/14F_selected_nonlinear_SHAP.png` | Selected nonlinear feature attribution |
| `step14_enhanced_ranking/figures/14F_correct_comparison.png` | Actual vs predicted: correct example |
| `step14_enhanced_ranking/figures/14F_incorrect_comparison.png` | Actual vs predicted: failure example |
| `step15_nonlinear_reward/tables/15E_test_metrics.csv` | Final extension comparison |
| `step15_nonlinear_reward/figures/15F_reward_curves.png` | Nonlinear reward curves |

The two-page project report summarizes the scientific motivation, dataset, methodology, quantitative findings, example comparison and limitations.

## 6. Repository organization and reproducibility

Suggested organization for the submission (retain the original challenge files):

```text
.
├── README.md
├── 1.3_README.md
├── Introduction.md
├── llm_decision_making.ipynb
├── 01_Decision_Making_Forensics.ipynb
├── 02_Decision_Forensics_SHAP.ipynb
├── Decision_Forensics_Materials_Science_Report.pdf
├── data/                              # Download locally from official source
└── outputs_shap_forensics/            # Generated by the final notebook
    ├── figures/
    ├── tables/
    ├── step13_strategy_analysis/
    ├── step14_enhanced_ranking/
    └── step15_nonlinear_reward/
```

The organizers' `llm_decision_making.ipynb` is the original starter notebook. Notebook 01 is our optional data-understanding and validation notebook. Notebook 02 is the standalone final analysis covering Steps 1–15; retain the fully executed final version rather than an earlier intermediate copy.

### Environment

The final experiment's saved environment output records Python 3.13.3, NumPy 2.3.0, pandas 2.3.0, SciPy 1.17.0, scikit-learn 1.9.0 and SHAP 0.54.1. The random seed was 42. Matplotlib, threadpoolctl and Jupyter/IPython are also used. The starter and AFM inspection notebooks additionally use igor2 and scikit-image.

To create an isolated environment on macOS or Linux, using an installed Python version compatible with the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter numpy pandas scipy scikit-learn matplotlib shap threadpoolctl igor2 scikit-image
jupyter notebook
```

This installs dependencies; it is not a fully pinned environment lockfile. For exact environment reproduction, export the package versions from the original execution environment.

### Run the final analysis

1. Obtain the dataset from the [official data folder](https://drive.google.com/drive/folders/16W7cHBUQkrmhtqxD47n8h-u4enUifmn6?usp=sharing) and place it under `data/` at the repository root. The final analysis expects GPT trace files numbered 0–2 and simulated trace files numbered 0–6. It also inventories the optional AFM file `scan_main_0000.ibw`.
2. Start Jupyter from the repository root and open the final SHAP notebook. Select the intended Python environment. If needed, change `DATA_ROOT` in Step 1 and restart/execute the notebook in order.
3. Run Steps 1–15 from a fresh kernel. The final notebook is standalone and does not require running Notebook 01 first. It processes the recorded candidate images locally, without a GPU or GPT API access.
4. Keep `RUN_TREE_SHAP=True` to reproduce all explanation analyses. If SHAP cannot be installed, the image-only prediction and exact linear explanation can still run with tree SHAP disabled.
5. Check the validation gates and the outputs under `outputs_shap_forensics/`.

The final validated inventory (three GPT and seven simulated traces) is the source of truth. Some starter-derived text in preliminary notebooks references eight simulated traces; the final analysis uses seven. If using the optional Notebook 01 supplied with the original development work, update its `EXPECTED_SIMULATED_FILES` enumeration from `range(8)` to `range(7)` and review any other hard-coded count checks. In the final notebook, the input inventory and decision integrity table are authoritative; replace any stale hard-coded load-status message with `len(traces)` if necessary. Only deserialize trusted organizer-provided pickle files. Input hashes are local reproducibility fingerprints, not externally verified signatures. Obtain permission before redistributing the original data.

## 7. Validation and limitations

The final executed analysis checked decision integrity, source-file fingerprints, chronological split isolation, fixed test IDs, and additive explanation consistency. Model selection in the later analyses used earlier validation decisions only.

Important limitations:

- Only three recorded GPT traces and a shared underlying AFM imaging context are available.
- Poor initial leave-one-trace-out performance limits claims about generalizing to entirely new agents or traces.
- Trace-specific preferences are descriptive associations. Differences may also reflect prompts, context, prior exploration, candidate order, or stochastic behavior that are not captured by the patch features.
- Exact-content hashing cannot rule out approximate duplicate images or spatial overlap.
- The strict subset contains only 26 decisions, and some candidate sets recur across traces; decisions are not necessarily statistically independent.
- The same test partition was reused across exploratory experiments. An independent evaluation on new scans and GPT traces is needed to validate the findings.
- Correlated features and the SHAP reference background influence the attribution. SHAP and ablation provide complementary evidence about the surrogate, not causal explanations of GPT's behavior.
- Image-derived descriptors are not automatically calibrated materials properties.

## 8. Conclusion

We developed an interpretable framework for reverse-engineering recorded autonomous microscopy decisions. The initial whole-trace transfer experiment revealed a lack of a reliably shared image-based objective. Learning separate rewards from earlier decisions in each trace improved prediction within the known traces, and texture, orientation and spatial feature engineering enhanced that approach.

The selected 48-feature linear reward offers a mathematical and explainable description of the observed preferences, while the relative gradient-boosted model offers a complementary nonlinear predictor. The strongest scientific contribution is not simply predicting a patch, but identifying measurable image characteristics that help explain a modeled preference and documenting where those explanations fail.

## Acknowledgments

We thank the organizers of **2026 ML for Microscopy**, and challenge contributor **Kamyar Barakati (University of Tennessee, Knoxville)**, for the Decision-Making Forensics challenge, starter notebook and dataset.

This repository documents the BearTrace team's solution. Original challenge materials and data remain attributable to their respective creators and subject to their applicable terms.
