# Development stage: Kaggle, Tesla T4 against Modal, NVIDIA L4

`reports/final/freeze.json` against `reports/reproducibility/modal_l4/freeze.json`. Same code, same data (checksums), different machines and GPUs.

## Decisions frozen before evaluation

| | Kaggle, Tesla T4 | Modal, NVIDIA L4 |
|---|---|---|
| main track | unet_sbd + v1 | unet_sbd + v1 |
| dev-calib F1 of the main track | 0.9714 | 0.9717 |
| acceptance threshold | 0.5 | 0.5 |
| certified failure-rate target | 0.1 | 0.1 |
| tuned thresholds of detector v2 | identical | |
| tuned threshold of the heatmap U-Nets (learned) | 0.55 | 0.45 |

## Ranking of all tracks on dev-calib scenes

Tracks without a network trained in the run: **14 of 14 identical** in F1 and mean error. Learned tracks: largest F1 difference **0.0012**.

| Track | F1 Kaggle, Tesla T4 | F1 Modal, NVIDIA L4 | F1 diff | error Kaggle, Tesla T4 (px) | error Modal, NVIDIA L4 (px) |
|---|---|---|---|---|---|
| unet_sbd + v1 (learned) | 0.9714 | 0.9717 | 0.0003 | 0.3258 | 0.3230 |
| unet_n2v + v1 (learned) | 0.9693 | 0.9691 | 0.0002 | 0.3499 | 0.3507 |
| gauss + v1 | 0.9580 | 0.9580 | 0.0000 | 0.4681 | 0.4681 |
| bm3d + v1 | 0.9398 | 0.9398 | 0.0000 | 0.6709 | 0.6709 |
| median + v1 | 0.9232 | 0.9232 | 0.0000 | 0.6024 | 0.6024 |
| nlm + v1 | 0.9138 | 0.9138 | 0.0000 | 0.7173 | 0.7173 |
| tv + v1 | 0.9119 | 0.9119 | 0.0000 | 0.6825 | 0.6825 |
| bm3d + v2 | 0.9079 | 0.9079 | 0.0000 | 0.5580 | 0.5580 |
| unet_n2v + v2 (learned) | 0.9069 | 0.9077 | 0.0008 | 0.3184 | 0.3204 |
| unet_sbd + v2 (learned) | 0.9048 | 0.9036 | 0.0012 | 0.3064 | 0.3041 |
| wavelet + v1 | 0.9043 | 0.9043 | 0.0000 | 0.6935 | 0.6935 |
| gauss + v2 | 0.9035 | 0.9035 | 0.0000 | 0.4012 | 0.4012 |
| nlm + v2 | 0.9032 | 0.9032 | 0.0000 | 0.6039 | 0.6039 |
| median + v2 | 0.8974 | 0.8974 | 0.0000 | 0.5103 | 0.5103 |
| raw + v2 | 0.8972 | 0.8972 | 0.0000 | 0.6396 | 0.6396 |
| tv + v2 | 0.8920 | 0.8920 | 0.0000 | 0.5520 | 0.5520 |
| wavelet + v2 | 0.8714 | 0.8714 | 0.0000 | 0.5876 | 0.5876 |
| raw + v1 | 0.8110 | 0.8110 | 0.0000 | 0.7426 | 0.7426 |

## Every other difference in the freeze

Model files and the fingerprint differ because the networks are retrained on a different GPU; all other differences are listed here.

* `static/plseg/weights`: `/tmp/trust118/data/external/weights_localization_model.pth` / `/vol/data/external/weights_localization_model.pth`
* `tuned/heat_threshold`: `0.55` / `0.45`
