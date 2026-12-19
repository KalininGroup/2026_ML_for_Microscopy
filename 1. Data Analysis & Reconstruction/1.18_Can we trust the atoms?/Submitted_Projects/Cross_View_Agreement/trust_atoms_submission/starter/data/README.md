# Public data and provenance

Data are downloaded separately; this repository does not redistribute the source datasets. The downloader's pinned sources are recorded in [sources.json](sources.json) and implemented in `src/atoms_challenge/sources.py`.

## ParticleLocSeg

**Henrik Eliasson, “Model Weights and Data”, Zenodo, 2024.**
[Dataset DOI 10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716).
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
Associated publication: Eliasson, H. and Erni, R., “Localization and segmentation of atomic columns in supported nanoparticles for fast scanning transmission electron microscopy”, npj Computational Materials (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0).
[Original author code](https://github.com/benke97/ParticleLocSeg).

| Source file | Download size | Purpose | Convention |
|---|---:|---|---|
| `experimental_test_set.pkl` | 1,329,340 bytes | 10 experimental images, evaluation only | Source points `(row,col)` pixels → our `(x,y)=(col,row)` |
| `simulated_SSIM_test_set.pkl` | 1,052,906,581 bytes | 500 base scenes × 12 noise variants | Source table `(x,y)` fractions → multiply by image width/height |
| `dataset.pkl` | 5,981,153,392 bytes | Optional 10,000 synthetic training images | Same fractional coordinates |

The experimental images depict supported nanoparticles. Synthetic scenes are **procedural images**, not multislice simulations. Pixel size is absent from these files: use pixels, not pm or nm. A paper-level acquisition calibration is not assigned to individual images without a verified mapping. The experimental file contains ten images, although the paper describes nine manually annotated experimental images; use the actual file count and retain this discrepancy in reports.

Derived NPZ files change format and coordinate order, and the challenge partitions the synthetic test scenes into development/evaluation groups. These changes must be acknowledged in reuse. Source particle/support class labels and density maps are not needed by the starter's all-column detection task and are omitted from its NPZ representation.

### Checksums and safe preparation

MD5 values are pinned from the Zenodo file metadata and detect corruption, not malicious replacement. Obtain the files through the cited source over HTTPS; check source provenance as well as checksums. The converter verifies bytes before reading. Its pickle reader rejects arbitrary Python globals and only permits necessary NumPy/pandas constructors. This reduces code-execution exposure but is not a resource-exhaustion sandbox. Do not use it for arbitrary unknown pickles.

The downloader validates an existing cache and fails on corruption rather than overwriting it. `--local-file` validates and copies a source without modifying the original. Raw downloads, prepared data, and outputs are Git-ignored. Preparation refuses to overwrite an existing manifest.

## Run the experimental dataset

The default download is only **1.33 MB**: ten annotated ParticleLocSeg experimental images. The downloader and converter verify its size and checksum.

```bash
python -m atoms_challenge.cli download
python -m atoms_challenge.cli prepare --source data/raw/experimental_test_set.pkl --out data/prepared/experimental
python -m atoms_challenge.cli baseline --data data/prepared/experimental --out outputs/experimental
```

Develop parameters on synthetic validation scenes, freeze them, then evaluate transfer on the ten experimental images.

If you already have the original source file, validate and copy it without altering it:

```bash
python -m atoms_challenge.cli download --local-file /path/to/experimental_test_set.pkl
```

If a download host is unavailable, download the exact file through its [Zenodo record](https://zenodo.org/records/10887716), then use this local-file command. Do not disable checksum checks.

## Use the controlled noise ladder

The **1.05 GB** synthetic test archive contains 500 base scenes, each with 12 noise variants. Preparation loads the entire pickle into memory even with `--max-scenes`; allow several GB of free RAM and disk. Synthetic tables require the optional pandas dependency.

```bash
python -m pip install -e '.[synthetic]'
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source data/raw/simulated_SSIM_test_set.pkl --max-scenes 30 --out data/prepared/ladder-30
python -m atoms_challenge.cli baseline --data data/prepared/ladder-30 --split validation --out outputs/ladder-validation
python -m atoms_challenge.cli baseline --data data/prepared/ladder-30 --split test --out outputs/ladder-test
```

Omit `--max-scenes` to prepare all 500 scenes. All variants of one base scene remain in the same split. The source's synthetic test set is deterministically partitioned into development-validation and evaluation subsets for this challenge; this is not the original authors' split. The optional **5.98 GB training archive** uses `download --kind training --allow-large` and `prepare --kind training --allow-large ...`; it is unnecessary for the starter. Existing model predictions in that archive are ignored.

## Optional Wei experimental transfer

**Jingrui Wei, Ben Blaiszik, Dane Morgan and Paul Voyles, “Benchmark Dataset for Locating Atoms in STEM images”, Materials Data Facility.**
[Dataset DOI 10.18126/E73H-3W6N](https://doi.org/10.18126/E73H-3W6N), **CC BY 4.0**.
Associated paper: Wei et al., “Benchmark tests of atom segmentation deep learning models with a consistent dataset”, Microscopy and Microanalysis 29(2), 552–562 (2023), [doi:10.1093/micmic/ozac043](https://doi.org/10.1093/micmic/ozac043).

1. Follow the DOI to the Materials Data Facility download entry and obtain `wei_atom.h5` (approximately 234 MB).
2. Record the source URL, license and SHA256 checksum of your downloaded file. Use that checksum to verify the file during import.
3. Import the experimental `/raw` images only:

```bash
python -m pip install -e '.[wei]'
sha256sum /path/to/wei_atom.h5
python -m atoms_challenge.cli prepare-wei --source /path/to/wei_atom.h5 --sha256 THE_RECORDED_SHA256 --out data/prepared/wei-experimental
python -m atoms_challenge.cli baseline --data data/prepared/wei-experimental --out outputs/wei-experimental
```

The audited benchmark file has 299 images (104 experimental, 195 simulated in its metadata). **The importer excludes ten mismatched raw records, leaving 94 experimental images for the main raw transfer result.** It does not replace them with processed images. Exclusions, source size/checksum and the audit-match status are recorded in `metadata.json`, and exclusions are printed as a warning. The importer selects `Type` beginning `exp`, reads coordinates as `(x,y)`, and converts positive finite `pixelsize_pm` to nm by dividing by 1000. Missing calibration remains missing. It requires `/raw` and `/imgs` shapes to agree. Inspect reference-coordinate overlays on `/raw` and verify pixel calibration before interpreting transfer results; equal array shapes alone do not establish alignment.

These experimental labels are approximate hand-labelled/fitted references. Keep them evaluation-only. The file includes materials and acquisition conditions with different calibrations, so pooled pixel errors are not a common physical measurement. Report per-image nm errors where calibration exists, and stratify by material in your transfer results.

### Wei integrity notice

The locally audited MDF download is:

| Property | Value |
|---|---|
| File | `wei_atom.h5` |
| Size | 233,921,879 bytes |
| SHA-256 | `1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f` |

This checksum identifies our inspected copy; it is **not an author-confirmed reference checksum**. We do not have an author-confirmed corrected file. A mismatch with catalog size/checksum metadata should be reported, not silently treated as a successful catalog verification. Record the actual source URL and checksum used in your submission.

In this copy, `/raw/0145`–`/raw/0154` are exact copies of `/raw/0144`, but their labels and pixel calibration describe a different scene: 146 coordinates at 10.95 pm/pixel, versus 297 coordinates at 15.46 pm/pixel for `0144`. Equal image shapes do not make those labels compatible. The importer excludes `0145`–`0154` and retains `0144`. Do not repair this by rescaling coordinates. All methods must use the same exclusions.

A different file hash triggers a warning that the snapshot has not been audited. The importer also checks whether those ten keys still duplicate `/raw/0144`, so repacking the HDF5 file does not bypass this safeguard. A genuinely changed array is not excluded by key alone in an unknown snapshot; this does not establish that it is corrected. Review its provenance and overlays before evaluation.

**If you already imported Wei data:** pull the update, reinstall if needed, and run preparation into a new directory, for example:

```bash
python -m pip install -e '.[wei]'
python -m atoms_challenge.cli prepare-wei --source /path/to/wei_atom.h5 --sha256 THE_RECORDED_SHA256 --out data/prepared/wei-experimental-corrected
python -m atoms_challenge.cli baseline --data data/prepared/wei-experimental-corrected --out outputs/wei-experimental-corrected
```

The original HDF5 file is not modified. Existing prepared files and results are not updated automatically. Check the new manifest has 94 images for the audited snapshot, then regenerate predictions/results against it; old predictions containing the excluded IDs will be rejected by the scorer.

**Optional processed-image analysis:** `/imgs/0145`–`0154` contains distinct, progressively blurred views with one identical coordinate set. Inspect overlays and report this as a separate ten-view, one-scene stress test, not ten independent acquisitions. Across the remaining 94 experimental records, `/imgs` is consistent with linear intensity rescaling to 8-bit values (less than one 8-bit level of residual from min–max scaling). This preserves the pixel grid, but quantization can affect noise statistics and fitted positions. Declare `/imgs` explicitly and use the same inputs for every method; do not silently mix these results into the raw transfer score. The supplied importer continues to read `/raw` only.

**Dependence and intervals:** repeated coordinate sets occur in `0000`–`0009`, `0023`–`0036`, and `0123`–`0130` plus `0144`. The excluded `0145`–`0154` also share one set. The importer now assigns matching coordinate sets the same `group_id` (ignoring annotation order). Keep each group together in resampling/confidence intervals; never split its variants between training and testing. This is a conservative dependence flag, not proof that different groups are independent. Merge additional known dependencies when appropriate. All imported Wei images remain evaluation-only.

**Separate provenance issue:** `0131`–`0140` are labelled simulated, but their provenance conflicts with the experimental dose-series description in the paper. Do not relabel them by assumption or use them for training/transfer claims pending clarification. The experimental-only importer already omits them.

## Prepared format

`manifest.csv` has `image_id,file,group_id,split,domain,noise_level,pixel_size_nm,source`. Each `images/<id>.npz` contains numeric arrays `image` (2D) and `xy` (N×2, column,row pixels); reads use `allow_pickle=False`. `metadata.json` identifies provenance, license, and preparation choices. ParticleLocSeg noise variants share a base-scene group; Wei groups flag identical reference-coordinate sets as described above. Blank calibration means unknown.
