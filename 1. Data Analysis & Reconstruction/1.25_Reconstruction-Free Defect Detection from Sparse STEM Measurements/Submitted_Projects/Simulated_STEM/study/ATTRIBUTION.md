# Sparse STEM Defect Detection · sources and contributions

This project addresses [challenge 1.25](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.25_Reconstruction-Free%20Defect%20Detection%20from%20Sparse%20STEM%20Measurements/1.25_README.md), proposed by Jie Fan and Hairong Qi. The following credits apply to the named components. The Apache text included with the project records the terms identified for the EMSeek source. No license is granted here for the package as a whole.

## Public WSe₂ benchmark

| Source | Role, terms and limits |
|---|---|
| Guangyao Chen, Wenhao Yuan and Fengqi You, [EMSeek paper](https://doi.org/10.1126/sciadv.aed0583) and [pinned Hugging Face collection](https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2) | Source of PNG images and bounding boxes. The [dataset card](https://huggingface.co/datasets/gary23ai/EMSeek/blob/8f4a987c78af743098459e5d467f2c1b5f5c11b3/README.md) lists Apache License 2.0 in prose. [Apache text for that source](EMSEEK-APACHE-2.0.txt). |
| Guangyao Chen, [EMSeek Dataset, Zenodo 18340509](https://doi.org/10.5281/zenodo.18340509), 2026 | This separate deposit records [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its WSe₂ archive index matches the same 107 images and 107 annotation files by name, size and CRC. It provides no additional independent test fields. |
| Chia-Hao Lee, Abid Khan, Pinshane Y. Huang and Bryan K. Clark, [original STEM dataset, v0.1.0](https://doi.org/10.5281/zenodo.7696721), 2023, and [Khan et al.](https://doi.org/10.1038/s41524-023-01042-3) | The original release records [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All 107 EMSeek WSe₂ images match min–max scaling and 8-bit truncation of the CycleGAN-generated **simulations**. The source archive also contains experimental images in separate collections. |

The license statements above belong to their respective records. Neither comparison of files nor attribution settles the provenance or reuse terms of every annotation. Use an authorized local copy. Preserve the source credits and transformations with any derived figures. Source data, annotation files and trained CNN weights are excluded from this package. No endorsement is implied.

### Reproducing the data selection

1. Use the pinned revision `8f4a987c78af743098459e5d467f2c1b5f5c11b3` and the [image](https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2/image) and [bbox](https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2/bbox) directories. Preserve the original bytes and unpadded integer stems. An independent December 16 metadata check matched all 107 image LFS hashes, all 107 annotation Git object IDs and their file sizes to both archived listings. This identifies a matching public revision. The original acquisition commit was unrecorded.
2. The [physical replay inventory](core/emseek/source-digests.txt) pins the 21 reused fields numbered 87–107. The [archived CNN protocol](CNN-METHOD.md) used a 107-pair snapshot with digest `9b76ccf10237bc9d2890310fbb544f2593310ba4557451a8e1309f39d07fe1c7`. For a matching snapshot, concatenate the 107 records in numeric order as `ID SHA256(PNG) SHA256(TXT)` with single spaces, lowercase hexadecimal hashes and an LF after every record. Hash this byte sequence with SHA-256. Each ID has one 1,024 × 1,024 grayscale PNG and a class-0 normalized YOLO text file. Box centers are converted to native pixel coordinates. The new sparse masks and added read noise are project transformations.
3. Keep all views, masks, crops and noise variants of a source together. Group any known common parent or sequence together. Historical IDs alone cannot establish specimen independence. A missing annotation is never an intact-field control. The added simulated intact fields and timing fixtures are separate studies.

## Software, models and simulation inputs

- The physical direct reader, reconstruction control, scheduling, native C++17 routines, original learning routines, operating thresholds and mathematical examples come from this project. [Code origins](core/ORIGIN.json) document the physical software. The [archived CNN method](CNN-METHOD.md) describes the separate learned study. No fitted CNN weights, field-wide fitting scripts, Fourier training path or third-party pretrained weights are furnished.
- Some simulation comparisons used a local thin-scattering model with tabulated coefficients credited to Earl J. Kirkland, [*Advanced Computing in Electron Microscopy*, second edition](https://doi.org/10.1007/978-1-4419-6533-2), via [abTEM 1.0.0b32](https://pypi.org/project/abTEM/1.0.0b32/) by [Madsen and Susi](https://doi.org/10.12688/openreseurope.13015.1). The distribution contains GPLv3 terms. The table and abTEM code are excluded. Separate redistribution terms for the table were not established.
- The challenge cites [FSHNet](https://github.com/icthrm/Sparse-Sampling-Reconstruction/tree/53c30f8b9fa68c03ab08edf27ea8c1310b4ced8a). No repository license file was identified at that revision. Its software and weights are excluded. The packaged completion control is the project's implementation.
- [CLI dependencies](requirements.txt) are external. The [NumPy](core/notices/numpy.txt), [SciPy](core/notices/scipy.txt) and [Pillow](core/notices/pillow.txt) notices match the listed CLI distributions. Use the [native reader requirements](optimized/source/requirements.txt) and a local compiler only for the optional native path. The [separate supplied-site simulation](../follow-up/README.md) uses PyTorch and generated data. The [3.12 notebook](requirements-notebook-312.txt), [3.14 notebook](requirements-notebook.txt) and [figure builder](science/requirements-figures.txt) have separate requirements. Each distribution retains its own terms.

The [physical reader fixture](example/README.md) comes from the project’s [drawing generator](core/readers/illustration.py), with no EMSeek images or external annotations. It uses preset simulated intensities, a documented interleave and the original physical reader. The files preserve the sparse input, planted coordinates and both ranked outputs.

Scientific plots use Matplotlib with DejaVu Sans. The SVGs contain glyph outlines. The [DejaVu notices distributed with Matplotlib 3.10.8](https://github.com/matplotlib/matplotlib/blob/v3.10.8/lib/matplotlib/mpl-data/fonts/ttf/LICENSE_DEJAVU) identify Bitstream, Inc., Tavmjong Bah and the DejaVu changes.

## Research contributions

[Author’s acknowledgment and experimental scope](../CONTRIBUTIONS.md)
