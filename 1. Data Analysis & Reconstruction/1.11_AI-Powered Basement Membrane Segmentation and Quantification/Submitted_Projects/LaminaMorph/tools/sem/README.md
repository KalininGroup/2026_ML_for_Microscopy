# SBF-SEM experiments on section 0031

These runs are separate from Streamlit inference. The public SEM bundle uses the E4 fold 0 backbone with the S3 decoder. The serial viewer propagates a seed mask for review. The experiments below align model probabilities. They never use propagated manual masks as evaluation labels.

## Results

All scores are percentages. Test refers to a spatial band of the same annotated section. We examined it repeatedly during development. Treat comparisons as exploratory.

| Experiment | Validation Dice | Test Dice | Test precision | Test recall |
|---|---:|---:|---:|---:|
| S3 decoder, threshold 0.5 |18.34|13.70|8.44|36.34|
| S4 full fine-tuning, 0.3 |22.31|14.65|10.13|26.43|
| S5 three-section mean, 0.2 |24.91|20.31|12.90|47.83|
| S6 weighted mean, 0.2, minimum 150 pixels |25.63|19.90|12.78|45.00|

At threshold 0.2, averaging three registered predictions increased Dice from 15.89% to 20.31%. At threshold 0.3, Dice rose from 14.65% to 21.31% (TP 2530, FP 14427, FN 4261). Both comparisons used S4 without component filtering. The latter is a sensitivity analysis. S6 selected the weighted configuration by validation Dice before scoring the test region.

## Protocol

Section 0031 has 4068 rows and 4638 columns. Training used columns [0,2630), validation [2758,3634), and testing [3762,4638). Each gap spans 128 pixels. Each region is normalized separately. The six other sections have no reference labels. Low precision limits automated morphometry.

S3 transferred the final decoder stages using the Colab notebook. S4 compared threshold adjustment, decoder refinement and full fine-tuning from E4 using cross-entropy plus Tversky loss. Validation selected full tuning at epoch 10. S5 aligned 0030 and 0029 to 0031 by successive Farneback flow, rejecting inconsistent round trips. S6 compared 1, 2, 3, 5 and 7 sections, mean, decay-weighted mean (0.7 per step), median and voting. It tested component filtering at 150 pixels. More sections did not improve the best validation result.

## Run on a CUDA workstation

Use a Python 3.11 environment with CUDA PyTorch, NumPy, Pillow, h5py and OpenCV. Run from a private working directory containing the following inputs.

- Original E4_0031.zip with config.json, tem.pt, 0031.png and mask.png from tools/export_E4.py. This requires the original training checkpoint and authorized data. The public web archive alone is insufficient.
- Original event1 NeXus files in data/raw/SEM_nxs_files/ named 03_Image_sequence_sorted_Hackathon0025.nxs through 0031.
- Copy S3_decoder.pt from the verified v1.0.0 E4_SEM.zip beside SEM_S4.py. Its SHA-256 is 74cfdf082c652c34bb32e8f041a0065c739238e942ae9be5717bd6c4820e3359.

Copy the scripts into that directory. Keep images, weights and run outputs private.

```bash
python -u SEM_S4.py
# Substitute the OUTPUT directory printed by S4 below.
python -u SEM_S5.py experiments/SEM_S4_20261217_204842
python -u SEM_S6.py experiments/SEM_S4_20261217_204842
```

S4 writes best.pt and config.json. Each stage creates a timestamped folder with review.zip. S6 checks the original S5 pixel counts. Retraining on different hardware can change results and trigger this check. Investigate discrepancies before comparing runs. The S4 time cap can also affect the number of epochs.
