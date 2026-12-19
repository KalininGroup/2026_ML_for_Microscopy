# `gpt2` zero-shot transfer protocol

- **Status:** DRAFT for review round 2. Not approved. No `gpt2` label has been read; nothing here may be executed until the reviewer has completed round 2 and the project lead has confirmed this document (D-029).
- **Implements:** D-013 (sequence), D-026 (representation), D-029 (timing).
- **Code, already written and exercised without labels:** `scripts/freeze_gpt01.py`, `scripts/run_gpt2_transfer.py`.

## 1. Question

`gpt2` is the only GPT trace recorded on its own candidate sets (set B). Do the reward functions learned from `gpt0` and `gpt1` on set A predict `gpt2`'s choices?

- If one of them does, that preference pattern is not tied to one run or one collection of candidate sets.
- If neither does, `gpt2` is a third behaviour, or is too noisy to tell, and the evaluation cannot separate those two (§6).

This is a test on **the same image, independently drawn candidate sets, a separate run**. It is not a test on new image content: 95 % of set-B DEV candidates lie within 5 px of a set-A DEV candidate (E-012).

## 2. What is frozen before any `gpt2` label is read

`scripts/freeze_gpt01.py --freeze` writes `reports/frozen/gpt01_content_models.json`, which is committed at once. It holds, for models fitted on the 70 set-A DEV steps only:

| Key | Model |
|---|---|
| `gpt0/raw`, `gpt0/display`, `gpt0/both` | `gpt0`'s content model under each fixed representation |
| `gpt1/raw`, `gpt1/display`, `gpt1/both` | the same for `gpt1` |
| `gpt0/selected`, `gpt1/selected` | pointer to the representation chosen for that trace by 4-fold step-grouped CV (D-026 B) |
| `shared/raw`, `shared/display`, `shared/both` | one coefficient vector fitted to `gpt0` and `gpt1` together |

For each model: feature columns, standardiser mean and scale (from set-A DEV candidates), ridge penalty, coefficients, and the SHA-256 of every file in `src/dmf/`. The transfer script refuses to run if any of those source files has changed since the freeze.

A **preview** of exactly these contents, which does not unlock anything, is in `reports/gpt01_freeze_preview.json`. On today's DEV data both traces select the representation `both` (`gpt0`: λ = 1; `gpt1`: λ = 10), so the two primary models happen to share a representation.

## 3. Evaluation set

The 70 set-B DEV steps (0–69) of `gpt2`. Steps 70–99 of set B stay LOCKED until the single final batch (D-012). Set-B candidate patches are used label-free, as they already are elsewhere.

## 4. Scores

Nothing is fitted. Each frozen model is applied as stored. Per model:

| Score | Why |
|---|---|
| **Mean rank of the chosen candidate − 0.5** (primary), 95 % bootstrap over the 70 steps | 0 if the model is unrelated to `gpt2`, positive if aligned, negative if opposed. Does not depend on how confident the model is |
| Mean log score − log(1/20), same bootstrap | The quantity used everywhere else; penalises confident wrong models, so it can be far below 0 (§5) |
| Top-1 with Wilson interval; top-3 | For the reader; chance is 5 % and 15 % |
| Model-implied top-1 | Compared with observed top-1 as a calibration check |

Because the models and the evaluation steps are both fixed, the bootstrap over steps has no cross-validation folds to condition on. The intervals are conditional on the frozen models.

Contrasts: `gpt0` model − `gpt1` model, in rank and in log score, for the selected models (primary) and for each fixed representation (sensitivity).

## 5. What 70 decisions can show — simulated before reading any label

`scripts/run_gpt2_transfer.py --power` applies the preview models to the real set-B DEV candidate sets and replaces `gpt2`'s choices by 2,000 simulated choice vectors per scenario (`reports/gpt2_transfer_power.json`).

| If `gpt2` chose … | `gpt0` model: rank − 0.5 | `gpt1` model: rank − 0.5 | `gpt0` model: log score − uniform | `gpt1` model: log score − uniform |
|---|---|---|---|---|
| uniformly at random | +0.001; interval above 0 in 2 %, below in 3 % | 0.000; above 2 %, below 3 % | **−1.08**; below 0 in 100 % | **−0.81**; below 0 in 100 % |
| exactly like the `gpt0` model | +0.343; above 0 in 100 % | −0.101; below 0 in 86 % | +0.82; above 0 in 100 % | −1.22 |
| exactly like the `gpt1` model | −0.141; below 0 in 98 % | +0.326; above 0 in 100 % | −1.83 | +0.78; above 0 in 100 % |

Three consequences for the protocol:

1. **The log score cannot be read against 0 for a transferred model.** A model that is unrelated to `gpt2` scores about one nat *below* uniform simply because it is confident. "Below uniform" therefore does not mean "opposed"; the rank score separates the two.
2. **The log-score contrast between the two models is biased when `gpt2` resembles neither.** Under random choices it favours the less confident model (`gpt1`'s) in 16 % of simulations. The rank contrast does not (2–3 %).
3. **Power is not the limiting factor in the best case.** If `gpt2` behaved exactly like either frozen model, 70 decisions would show it essentially always. This is the best case — the simulated agent *is* the model being scored. A real agent that only partly resembles a model gives a smaller effect, and the recovery benchmark puts the loss from estimating a model on 70 decisions at 0.04–0.08 nats.

## 6. Readings fixed in advance

| Outcome on the rank score | Statement |
|---|---|
| Interval of a model's rank − 0.5 is above 0 | "`gpt2`'s choices are predicted by the model learned from that trace" |
| Interval below 0 | "`gpt2`'s choices run against that model" |
| Interval includes 0 | "No detectable relation" — with the interval quoted; not "no relation" |
| A model's interval is above 0 **and** the rank contrast favours it | "`gpt2` behaves more like that trace than like the other" |
| Both above 0, contrast includes 0 | "Predicted by both; not distinguishable" |
| Neither above 0 | "`gpt2` is not predicted by either model"; whether it follows a third objective is then a question for its own model (§7), not for this test |

No thresholds on effect size. No model, feature, representation or hyper-parameter changes after the labels are read. Anything computed beyond the tables of §4 is labelled exploratory.

Wording, as everywhere: "behaves as if", "is predicted by". No statement about `gpt2`'s prompt, instructions or internal objective.

## 7. Order of operations

1. Review round 2 complete; the lead confirms this protocol.
2. `python scripts/freeze_gpt01.py --freeze`; commit the freeze file.
3. `python scripts/run_gpt2_transfer.py` — once; commit `reports/gpt2_transfer_dev.json`.
4. Only then: `gpt2`'s own content model on set-B DEV with the unchanged pipeline (nested CV, representation chosen by inner CV), and the reverse transfer of that model to `gpt0` and `gpt1` on set-A DEV.
5. Set-B LOCKED: untouched until `configs/final_eval_frozen.json` exists and the single LOCKED batch is run.

A three-way pooling comparison on shared folds is not possible, because `gpt2` answered different candidate sets. The three traces are compared through the transfer matrix instead (each trace's model scored on each other trace's DEV steps; the diagonal from nested CV).

## 8. Open points for the reviewer and the lead

1. **Primary models.** Proposed: the per-trace selected models (D-026 B), with fixed-representation results as sensitivity. Alternative: one fixed representation as primary, so that the contrast is representation-matched by design and not by coincidence.
2. **Primary score.** Proposed: rank, because of §5. This departs from "log score everywhere"; the log score is still reported.
3. **Shared model.** Included as a comparator. Is it worth a row, or does it add comparisons without a question behind it?
4. **Is anything in §6 still open to post hoc choice?**
