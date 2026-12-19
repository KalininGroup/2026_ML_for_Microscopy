# Supplementary reproduction of the author’s PPO benchmark

Kevin Zhang supplied five validation folds for each of three training seeds. We evaluated existing weights. We did not retrain the 15 policies. The all-40 model had seen every volume and was excluded. The checkpoints and private manuscript are not distributed.

| Step cap | PPO exact stop, mean ± sample SD across seeds | Our one-axis version | Our joint version |
|---|---:|---:|---:|
| 25 | 66.12% ± 0.54 pp | 38.23% | 72.17% |
| 50 | 80.52% ± 0.58 pp | 62.05% | 90.64% |

**PPO was stronger when both policies were restricted to single-axis commands.** The joint version can change several controls between observations. Its higher scores reflect different permissions as well as policy differences. The numbers do not establish that our estimator is better than PPO. The supplied models are not eligible for a session-held-out comparison because every held-out volume has a same-date sibling in training.

## What was measured

Every seed covered all 25,346 starts at both caps. We first averaged successes within each volume, then gave all 40 volumes equal weight, then averaged across the three seeds. This gives 152,076 episodes, not 152,076 independent samples. Both scores fell inside the prespecified 0.1-point tolerance. Report sample standard deviations across seeds separately from uncertainty about specimen transfer.

The upstream evaluator starts at zero actions and charges STOP. Our raw-image comparison charges the initial image, with STOP free. Both allow up to cap minus one moves before a successful STOP. Timeouts and exits can have different final positions and charges, as shown in the [accounting check](../Accounting.md). We restrict the cross-engine comparison to exact stops.

The checkpoints identify a training source revision distinct from the public benchmark revision. We checked the action maps, 47-element layout, normalizers and provenance, and used the public evaluation environment with official feature tables. We read only PyTorch state dictionaries with restricted weight loading. Actor tensors matched the serialized policy in all 15 archives. The NumPy actor implements three tanh layers and deterministic argmax over 13 logits. In a separate check, 480 raw Gym trajectories from two starts per volume, per seed and budget exactly matched the sequence of actions and success labels. All 12,878 decisions in that sample agreed with direct PyTorch evaluation. The sample uses the first two starts in the upstream ordering and cannot guarantee identical logits on every frame.

## Verification

Run the following command at the root of a disposable extracted copy. It checks every action prefix, fold exclusion and recorded outcome, then regenerates the score tables from the saved action logs. Python 3.12 is sufficient.

    python -I -B native/PPO/summarize.py

[Protocol](Protocol.md) · [Input and code digests](lock.json) · [Volumes](volumes.csv) · [Exact results](results.json) · [Raw replay check](raw.json) · [PyTorch agreement](parity.json)

For independent inference, obtain the original archive from its author. The archived scripts expect PPO_SOURCE to point to the extracted folder beside its matching ZIP, KG_UP to the official checkout, KG_TRAIN to the checkout containing the original feature and margin tables, SEM_DATA to the extracted image dataset, and NATIVE_WORK to a writable private folder. Use a disposable copy and the [research environment](../requirements.txt) with PyTorch. The run used PyTorch 2.13.0 and CPU inference. Execute prepare.py, evaluate.py, summarize.py, raw.py and parity.py in that order. The author package lists a different training software environment. This supplementary check was run after the original private release and the independent review. It made no changes to the earlier score tables or rules.

