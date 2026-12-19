# Stand-in data and split (input for T1)

How the data that B0 (PR #13) trained on was made. These scripts are a starting point for T1, not the official split: the organisers' prepared 143/20/7 subset is not public yet. The split they produce now is [`data/splits/split_v2.json`](../../data/splits/split_v2.json), which keeps overlapping fields together (see the leakage audit below). [`split_v1.json`](../../data/splits/split_v1.json) is the older, leaky split that B0 in PR #13 trained on (the same file as `~/mh3data/splits/split_v1.json` on the hub); it stays in the repo as the record of those runs.

## Source and license

- **Data:** Medghalchi et al., *Automated Segmentation of Large Image Datasets using Artificial Intelligence for Microstructure Characterisation and Damage Analysis*, Zenodo, 2024, [doi:10.5281/zenodo.11224127](https://doi.org/10.5281/zenodo.11224127), **CC BY 4.0**. We use the `Data/` folder of `1_GAN/Data.zip`.
- **Paper:** Medghalchi et al., *Materials & Design* (2024), [doi:10.1016/j.matdes.2024.113031](https://doi.org/10.1016/j.matdes.2024.113031).
- **What we changed:** masks converted from RGB to labels 0/1/255, images and masks cropped to 512×512, crop files left out, our own split (all described below). The repo holds only the split files and these scripts, not the images.

## Commands

Run on the hub (or any machine), standard library plus numpy and Pillow:

```bash
python scripts/standin_data/fetch_data.py --out data/raw                     # ~45 s, 131 MB
python scripts/standin_data/prepare_data.py --src data/raw/extracted/Data --out data/raw/benchmark
python scripts/standin_data/to_plan_format.py --bench data/raw/benchmark --out ~/mh3data
python scripts/standin_data/check_overlap.py --bench data/raw/benchmark      # leakage audit, ~1 min
```

Expected output of `prepare_data.py`: 171 pairs; ferrite 71.43%, martensite 28.14%, ignore 0.42% of pixels; split `{'test': 7, 'val': 20, 'train': 143, 'unused': 1}`.

## What each step does

1. **`fetch_data.py`:** Zenodo 11224127 is one 3.65 GB zip, of which 3.24 GB are nnU-Net checkpoints. The images and masks are a single 131 MB member, `Microstructure_Segmetation/1_GAN/Data.zip`. The script reads the zip's index with HTTP range requests, downloads only that member, checks its CRC and extracts it.
2. **`prepare_data.py`:**
   - **Files used:** `Data/images_256/<n>.png` and `Data/masks_256/<n>.png` (the folder name says 256, but the images are about 512 px). The 684 `*_cropped_*` files are cut from these fields, so they are excluded.
   - **Ids are the archive's file names, unchanged:** `0.png` … `170.png`, so **171 fields, ids 0–170** (not 1–170, and not the 170 the challenge text mentions).
   - **Masks are RGB.** Mapping:
     - (62,38,168) → 0 ferrite
     - (20,190,184) → 1 martensite
     - (249,251,21) damage → 255
     - (0,0,0) → 255 (a 1-px border in 3 fields)

     Any other colour stops the script with an error.
   - **Size:** 7 fields have a mask 1 px larger than the image, and sizes are 512 or 513. Image and mask are both cropped to 512×512 from the top-left.
   - **Test** = the paper's 7 test fields, **ids 164–170**. The archive's `2_ForResults_Presentation/DBGAN_vs_nnUNET_512_withGTs_ConfMat/27..33` ground truths match fields 164–170 exactly (martensite IoU 1.000; the next best match is 0.38).
   - **Val / train:** the other 164 fields are sorted by `sha256("<seed>:<id>")`. Each overlapping pair (table below) is one group, sorted by its smaller id. Groups fill val up to 20, then train up to 143, and 1 field is left over (**id 43, unused**). A pair is never split. Val is **not** stratified by martensite fraction.
3. **`to_plan_format.py`:** copies to `<out>/processed/images|masks` and writes `<out>/splits/split_v2.json` (recomputed with `make_split`, so an older `benchmark.json` can't give the old split), the layout `src/mh3` reads (`MH3_DATA`, `MH3_SPLIT`).

## Leakage audit (`check_overlap.py`)

The crops were the only thing excluded at first. The full fields were checked afterwards, all 14,535 pairs. Method: phase correlation on 128 px thumbnails, then the pixel correlation of the overlapping region at full resolution. Unrelated fields score about 0; overlapping views score 0.7–0.9.

**10 pairs of fields overlap: neighbouring views of the same micrograph, 66–98% overlapping.**

|  a |   b | splits | overlap | pixel r |
|---:|----:|---|---:|---:|
| 58 | 146 | **train / val** | 84% | 0.90 |
| 26 | 147 | **train / val** | 67% | 0.87 |
| 41 | 82 | train / train | 70% | 0.90 |
| 27 | 148 | train / train | 67% | 0.90 |
| 47 | 52 | train / train | 98% | 0.88 |
| 149 | 152 | train / train | 97% | 0.88 |
| 120 | 123 | train / train | 73% | 0.87 |
| 49 | 55 | train / train | 95% | 0.86 |
| 24 | 28 | train / train | 95% | 0.83 |
| 121 | 122 | train / train | 96% | 0.69 |

- **Two val fields (146, 147) have a near-copy in train (58, 26).** So `split_v1` leaks, and B0's val scores in PR #13 are slightly optimistic. The effect is the same for every track, because they all share the split, but it should be fixed.
- **The test fields 164–170 overlap with nothing.**
- **Fix, in `split_v2`:** each overlapping pair is one group, kept inside one split (`OVERLAP_PAIRS` in `prepare_data.py`). Compared with `split_v1`, only 4 fields move: 146 and 147 go to train (next to 58 and 26), and 18 and 25 go to val. Test is unchanged. B0 was re-run on `split_v2` (results in `results/split_v2/`).

## Test exposure (R4)

- The 7 test fields 164–170 are the paper's test set, so the paper's results on them (GAN and nnU-Net) are public. Our only contact with them so far: their masks were compared with the paper's ground-truth files to identify them (see step 2).
- Our code never scores test during development: `run_experiment` and `train.py` refuse the test split. Test is evaluated once, at the end (T12).
- No result file in `results/` contains test scores (checked Thu 17 Dec).
