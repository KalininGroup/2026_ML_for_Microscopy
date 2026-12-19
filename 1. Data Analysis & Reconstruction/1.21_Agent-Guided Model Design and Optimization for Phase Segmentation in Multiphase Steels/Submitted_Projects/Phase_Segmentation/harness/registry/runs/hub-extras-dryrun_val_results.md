# Results: DRY RUN on the validation images, not a test result (20 images)

| Measure | B0 | B2 | B3 |
|---|---|---|---|
| IoU ferrite | 0.9163 | 0.9198 | 0.9163 |
| IoU martensite | 0.8028 | 0.8128 | 0.8028 |
| mIoU | 0.8595 | 0.8663 | 0.8595 |
| precision ferrite | 0.9555 | 0.9608 | 0.9555 |
| recall ferrite | 0.9571 | 0.9557 | 0.9571 |
| precision martensite | 0.8925 | 0.8908 | 0.8925 |
| recall martensite | 0.8887 | 0.9028 | 0.8887 |
| martensite fraction error, signed (pp) | -0.12 | +0.38 | -0.12 |
| ferrite fraction error, signed (pp) | +0.12 | -0.38 | +0.12 |
| phase fraction error, mean absolute (pp) | 1.18 | 1.50 | 1.18 |
| validation IoU martensite of the same run | 0.8028 | 0.8128 | 0.8028 |
| tries | 3 | 4 | 4 |
| kept tries | 0 | 1 | 0 |
| GPU minutes | 24.0 | 32.0 | 32.0 |
| LLM calls | 0 | 48 | 49 |
| tokens in | 0 | 387388 | 357231 |
| tokens out | 0 | 24144 | 26078 |
| LLM cost (USD) | 0.00 | 2.03 | 1.07 |

Final model per track (chosen on validation only):

- **B0**: run `B0-20261216-234517-aac645`, B0 run with the lowest seed. Config: `{"arch": "unet", "encoder": "resnet34", "loss": "ce+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}`
- **B2**: run `B2-20261217-153251-9dbc86`, best kept try on validation. Config: `{"arch": "unet", "encoder": "resnet34", "loss": "focal+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}`
- **B3**: run `B0-20261216-234517-aac645`, no kept try in B3, so its final configuration is B0: B0 run with the lowest seed. Config: `{"arch": "unet", "encoder": "resnet34", "loss": "ce+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}`

IoU, precision and recall are pooled over all pixels; ignored pixels (255) are left out. Fraction errors are per image, in percentage points; + means too much of that phase. Effort is summed over every try in the logbook, also failed and reverted ones; B0's tries are its seed runs.
