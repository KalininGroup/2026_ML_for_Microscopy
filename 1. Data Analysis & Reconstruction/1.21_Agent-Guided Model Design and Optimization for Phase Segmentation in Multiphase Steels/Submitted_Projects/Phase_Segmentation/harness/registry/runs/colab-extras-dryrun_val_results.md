# Results: DRY RUN on the validation images, not a test result (20 images)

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
| ferrite fraction error, signed (pp) | +0.17 | -0.46 | -0.02 |
| phase fraction error, mean absolute (pp) | 1.61 | 1.52 | 1.14 |
| validation IoU martensite of the same run | 0.7949 | 0.8233 | 0.8148 |
| tries | 3 | 4 | 4 |
| kept tries | 0 | 2 | 1 |
| GPU minutes | 24.0 | 32.0 | 32.1 |
| LLM calls | 0 | 43 | 54 |
| tokens in | 0 | 332883 | 424924 |
| tokens out | 0 | 21022 | 32507 |
| LLM cost (USD) | 0.00 | 1.75 | 1.37 |

Final model per track (chosen on validation only):

- **B0**: run `B0-20261217-104720-e187cc`, B0 run with the lowest seed. Config: `{"arch": "unet", "encoder": "resnet34", "loss": "ce+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}`
- **B2**: run `B2-20261217-121447-910159`, best kept try on validation. Config: `{"arch": "unet", "encoder": "resnet34", "loss": "ce+dice", "martensite_weight": 1, "augment": "flips+brightness+scale", "crop": 512, "lr": 0.001, "postprocess": "none"}`
- **B3**: run `B3-20261217-125455-b62c23`, best kept try on validation. Config: `{"arch": "unetplusplus", "encoder": "resnet34", "loss": "ce+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}`

IoU, precision and recall are pooled over all pixels; ignored pixels (255) are left out. Fraction errors are per image, in percentage points; + means too much of that phase. Effort is summed over every try in the logbook, also failed and reverted ones; B0's tries are its seed runs.
