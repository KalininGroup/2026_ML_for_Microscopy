# Beyond Vision: Same Image, Different Revealed Preferences

*Reverse-engineering AI decision-making in autonomous microscopy*

**Team Beyond Vision** · ML for Microscopy Hackathon 3, challenge 1.3 (Decision-Making Forensics) · December 2026

**What makes a microscopy patch valuable to an AI agent?** An LLM agent was shown 20 patches (20 × 20 px) of one AFM image and picked one, 100 times per run. From candidates and picks alone, we infer what each of three GPT runs behaves as if it values. A small, interpretable reward function predicts held-out picks above chance in all three runs (20%, 23% and 47% top-1 against 5%). The reward functions differ between runs and transfer poorly from one run to another. `gpt0` and `gpt1` answered identical candidate sets (`gpt2` its own, from the same image), so a difference between them is a difference in choice, not in what was offered.

## Method

**Reward function.** Each decision is a conditional logit over its 20 candidates. The utility of patch *i* is *U*ᵢ = Σₖ *w*ₖ *z*ᵢₖ, a ridge-penalised weighted sum of 11 standardised patch-content features in four families: intensity, contrast, edges (including a positive-curvature proxy) and texture. The choice probability is *P*ᵢ = exp(*U*ᵢ) / Σⱼ exp(*U*ⱼ). Features are computed on the raw patch, on the patch rescaled to its own intensity range, or both (up to 22), chosen by cross-validation within the training data. Each run has an interpreted *explanation model* and a scored *prediction model*.

**70/30 protocol.** Modelling used the first 70 decisions of each run (nested cross-validation). The last 30 were held out and were not used for feature design, fitting or model selection. Before they were scored, the models, baselines, three accuracy endpoints, four directional comparisons and every prediction were frozen in one sealed record. The evaluation ran once; nothing was refitted or re-selected afterwards.

**Prediction is not identification.** In simulations with planted objectives and 70 decisions, the fitted model predicted new candidate sets almost as well as the true objective (29% against 31%; 20% against 21%), but recovered the largest planted weight in 25 of 30 replicates when one weight dominated and in only 6 of 30 when several were similar. We therefore interpret feature families and directions, and a single feature only where the evidence supports it.

## Results on 30 held-out decisions per run (chance 5%)

The frozen prediction models scored **6/30, 7/30 and 14/30 (20%, 23%, 47%)**. The one-sided exact binomial p-values against chance (unadjusted: 0.0033, 0.0006, 4 × 10⁻¹¹) are all below the Bonferroni threshold 0.05/3: each run is predicted above chance (Figure 1). Held-out accuracy is lower than the development estimates (32%, 36%, 55%), and single-feature rules chosen in development failed (1, 2 and 4 of 30).

![Figure 1](abstract/fig1_heldout_accuracy.png)

**Figure 1.** Held-out top-1 accuracy of the frozen prediction models (bars; lines: nominal 95% Wilson intervals), chance (dashed) and the organisers' example reward, largest mean intensity (grey). "Above chance" refers to the dashed line; the gap to the grey bars (14 against 9 for `gpt2`) is descriptive and was not tested.

**Revealed preferences.** `gpt0` behaves as if it prefers patches scoring high on the positive-curvature proxy (dark valleys between brighter bands, band edges). `gpt1` is associated, at the level of feature families, with smoother patches that are bright relative to their own range. `gpt2` behaves as if it prefers fine-scale edges with a low spread of intensities, both measured on the self-rescaled patch — not necessarily low absolute contrast in the image.

**All four pre-specified directional comparisons met their held-out criterion** (Bonferroni-adjusted 98.75% bootstrap intervals; log-score differences in nats per decision):

- `gpt0` and `gpt1` are better predicted by separate than by shared weights: +0.41 [0.18, 0.63];
- removing the curvature feature hurts prediction of `gpt0`: +0.40 [0.14, 0.67];
- removing the edges family hurts prediction of `gpt2`: +0.60 [0.10, 1.09];
- the `gpt0` model ranks `gpt2`'s picks below chance: mean rank − 0.5 = −0.29 [−0.39, −0.16].

**Limited transfer.** Each run's held-out picks are ranked above chance by its own model (+0.31, +0.29, +0.36); the six cross-run estimates are at or below chance (−0.29 to −0.03). Only the fourth comparison above was confirmatory; the others are descriptive, and two intervals include zero. The runs show different revealed preference patterns; shared components are not excluded.

## Scope and limits

- **Predictive descriptions, not mechanism.** The models do not identify the agent's reasoning, prompt or a unique objective. Ablations show predictive contribution, not causal or physical structure; what the agent was shown is unknown.
- **Same image.** 94–95% of held-out candidates lie within 5 px of a development candidate: unseen candidate sets, not new image content.
- **Small samples.** Intervals are wide, bootstrap intervals approximate, and the two test families separate. The models look over-confident on these decisions (implied top-1: 33%, 34%, 55%).
- **Not pre-specified.** A raw-feature model for `gpt1` scored 10/30 against the pre-specified model's 7/30, with a lower log score; we report the pre-specified model.
- **Held-out data.** An early format audit, before the split was fixed, summarised all records (chosen index and position, consistency checks) without relating any choice to image content. Later protection was logged and logical, not isolation.

## Reproducibility

The repository holds code, results, frozen records, logs, and a notebook that rebuilds the final tables from aggregate results without raw data. The organisers' data and step-level held-out choices are not redistributed.
