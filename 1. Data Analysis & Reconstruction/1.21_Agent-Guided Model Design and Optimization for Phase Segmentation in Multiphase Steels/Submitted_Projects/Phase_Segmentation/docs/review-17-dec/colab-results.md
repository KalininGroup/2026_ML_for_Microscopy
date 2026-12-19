# Colab runs of 17 Dec: B0, B2, B3 (validation only)

Not the official hub runs. Trained on a Colab L4 GPU from branch `exp/t5-method` (agent loop v1 with the fixes of draft pull request 50). The split is identical to `data/splits/split_v2.json`. The test images were never read. Whether these runs count is the team's decision.

Notebook: `notebooks/mh3_colab.ipynb` on branch `chore/colab-notebook`.

## Baseline B0 on this GPU

Martensite IoU per seed: 0.7949, 0.8067, 0.7996. Mean 0.800 (hub V100: 0.803).

## Tries

| Track | Try | Change | Martensite IoU | Decision | Quotes cited | LLM cost (USD) |
|---|---|---|---|---|---|---|
| B2 | 1 | augment: flips+brightness+scale | 0.8141 | keep | 3 | 0.58 |
| B2 | 2 | crop: 256 | 0.8085 | revert | 3 | 0.46 |
| B2 | 3 | lr: 0.001 | 0.8233 | keep | 0 | 0.24 |
| B2 | 4 | loss: focal+dice | 0.8242 | revert (gain 0.0010 < 0.005) | 2 | 0.47 |
| B3 | 1 | augment: flips+brightness | 0.8045 | revert | 0 | 0.29 |
| B3 | 2 | martensite_weight: 2 | 0.8082 | revert (gain 0.0049 < 0.005) | 1 | 0.21 |
| B3 | 3 | arch: unetplusplus | 0.8148 | keep | 4 | 0.58 |
| B3 | 4 | lr: 0.001 | 0.8192 | revert | 0 | 0.30 |

5 of 8 tries cite at least one verified passage. Several cited passages speak against the agent's own change.

A second B2 run (own results folder and literature cache, 2.33 USD):

| Try | Change | Martensite IoU | Decision | Quotes cited | LLM cost (USD) |
|---|---|---|---|---|---|
| 1 | augment: flips+brightness+scale | 0.8192 | keep | 0 | 0.61 |
| 2 | arch: unetplusplus | 0.8209 | revert (gain 0.0017 < 0.005) | 1 | 0.64 |
| 3 | lr: 0.001 | 0.8275 | keep | 0 | 0.62 |
| 4 | loss: focal+dice | 0.8069 | revert | 0 | 0.46 |

It kept the same two changes as the first B2 run and ended at 0.8275 (first run: 0.8233). It cited a passage in only 1 of 4 tries. Over all three agent runs, 6 of 12 tries cite a verified passage.

## Results table from `scripts/final_test.py --dry-val` and `scripts/make_results.py --dry-val` (pull request 49)

DRY RUN on the 20 validation images, not a test result.

| Measure | B0 | B2 | B3 |
|---|---|---|---|
| IoU ferrite | 0.9128 | 0.9244 | 0.9214 |
| IoU martensite | 0.7949 | 0.8233 | 0.8148 |
| mIoU | 0.8538 | 0.8738 | 0.8681 |
| precision ferrite | 0.9532 | 0.9639 | 0.9592 |
| recall ferrite | 0.9556 | 0.9576 | 0.9590 |
| precision martensite | 0.8884 | 0.8959 | 0.8977 |
| recall martensite | 0.8830 | 0.9104 | 0.8982 |
| martensite fraction error, signed (pp) | -0.17 | +0.46 | +0.02 |
| phase fraction error, mean absolute (pp) | 1.61 | 1.52 | 1.14 |
| tries | 3 | 4 | 4 |
| kept tries | 0 | 2 | 1 |
| GPU minutes | 24.0 | 32.0 | 32.1 |
| LLM calls | 0 | 43 | 54 |
| tokens in | 0 | 332883 | 424924 |
| tokens out | 0 | 21022 | 32507 |
| LLM cost (USD) | 0.00 | 1.75 | 1.37 |

The B0 column is the seed 0 run (0.7949), the lowest of the three seeds, as the script picks the lowest seed number.

Final configuration per track, chosen on validation only:

- **B0:** `unet`, `resnet34`, `ce+dice`, weight 1, `flips`, crop 512, lr 0.0003, no postprocess.
- **B2:** as B0 with `augment: flips+brightness+scale` and `lr: 0.001`.
- **B3:** as B0 with `arch: unetplusplus`.

## Limits

- One seed per try. The baseline moves by about ±0.006 between seeds here, so gains below that can be chance.
- The keep rule compared try 1 with the stored hub B0 mean (0.803), not with the Colab B0.
- Quotes are checked for exact wording, not for relevance to steel.
- The files are in `results/colab_l4/` (B0, B2, B3, results table, figures) and `results/colab_l4_b2_run2/`. Left out: model weights, prediction and error-map images, the paper cache and the agent traces.
