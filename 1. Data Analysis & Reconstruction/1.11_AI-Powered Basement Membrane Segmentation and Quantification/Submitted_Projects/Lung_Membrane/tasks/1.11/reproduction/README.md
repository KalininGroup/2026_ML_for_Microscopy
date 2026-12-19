# 1.11 · Paired score replay

Run `python3 -IB tasks/1.11/reproduction/replay.py` from the repository root with Python 3.10 or later. No images, model weights, training or downloads are needed.

The two TEM inputs are the public, per-case score tables [k_effb4](../solutions/frane/out/k_effb4.json) and [ens_all](../solutions/frane/out/ens_all.json) at revision `4c8fc35b2aaeb53594069581977851d0304a594c`. Match their nine `per` keys, sort by key, replace names by indices 1–9, and take Dice from both and clDice from the ensemble. The checker averages before rounding. Six of nine paired Dice values improve. The mean moves from 0.6738 to 0.6782 and the ensemble mean clDice is 0.8231. The nine masks do not establish independent specimen generalization.

The two numbers in `external.json` come from `sbf_external_test` in the published [measurements](../solutions/frane/out/final_measurements.json). That separate four-model check failed on a different modality. Its aggregate is checked for consistency only. The replay cannot recover the masks, validate morphology, or establish transfer. Access to any original inputs and new runs remains with the owner.
