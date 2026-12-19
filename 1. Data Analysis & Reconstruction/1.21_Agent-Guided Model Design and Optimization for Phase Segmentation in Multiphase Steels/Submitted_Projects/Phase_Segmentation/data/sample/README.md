# Sample fields

Three SEM fields of DP800 dual-phase steel with their ground-truth masks, for the demo notebook, `scripts/predict.py` and quick tests without the full dataset.

| id | split (`split_v2`) | martensite fraction |
|---|---|---|
| 101 | val | 16% |
| 69 | val | 27% |
| 18 | val | 53% |

- `images/<id>.png`: 512 × 512 grayscale SEM image.
- `masks/<id>.png`: labels 0 ferrite, 1 martensite, 255 ignored (damage). The masks look black in an image viewer, because the values are 0 and 1.

They are validation fields on purpose: the demo must not show predictions on the test fields (164–170).

**Source and licence:** Zenodo record 11224127, *Microstructure_Segmetation.zip*, `1_GAN/Data.zip` (`images_256/<id>.png`, `masks_256/<id>.png`). Licensed CC BY 4.0. Converted with `scripts/standin_data/prepare_data.py` (the RGB masks are mapped to labels, and the images are cropped to 512 × 512).
