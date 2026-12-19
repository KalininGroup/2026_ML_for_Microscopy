# Source: the dataset paper

**Medghalchi, Kortmann, Lee, Karimi, Kerzel, Korte-Kerzel**, *Automated Segmentation of Large Image Datasets using Artificial Intelligence for Microstructure Characterisation, Damage Analysis and High-Throughput Modelling Input*. RWTH Aachen.

- Published version: Materials & Design (2024), https://doi.org/10.1016/j.matdes.2024.113031. This is the DOI that the Zenodo record and the proposal give. The publisher page blocks automated downloads.
- Our copy: the arXiv preprint [2401.01147](https://arxiv.org/abs/2401.01147) (v3, Mar 1, 2024, 37 pages) → [Medghalchi2024_Automated_Segmentation_DP800_arXiv2401.01147.pdf](Medghalchi2024_Automated_Segmentation_DP800_arXiv2401.01147.pdf). It has the same title and authors as the Zenodo record.
- The notes below cover pages 1–16 (methods and results). Pages 17–37 (applications: phase fraction vs. field size, FE meshing, damage analysis) are not summarized yet.

## Material and imaging (Sec. 2.2)

- Commercial **DP800** dual-phase steel (ThyssenKrupp), tensile strength ~800 MPa. Made of ferrite (soft, ductile matrix) and martensite (hard, brittle islands and bands).
- 1.5 mm sheet, dog-bone specimens strained uniaxially along the rolling direction (Proxima 100 microtensile stage). Straining creates **damage**: voids from martensite cracking and from ferrite–martensite interface decohesion.
- Preparation: grinding (800–4000 grit), diamond polish (6/3/1 µm), OPS (colloidal silica), then **1% Nital for 10 s**. The etch attacks ferrite preferentially, which gives the phase contrast: **martensite light grey, ferrite darker grey, damage black**.
- The martensite is **banded** along the rolling direction, so the local martensite fraction varies a lot from field to field.

## Labels (Sec. 2.1)

- Drawn by hand in the MATLAB 2018a Image Labeler. **171 images, 512 × 512 px, 32 px/µm** (each image is a 16 × 16 µm field).
- Classes: ferrite, martensite, damage.
- Left **unlabelled** on purpose: very thin martensite islands and OPS polishing remnants. This means the "ground truth" is coarser than a pixel-precise mask. Sec. 4.1.1 / Fig. 14 discuss how this subjectivity affects the metrics.

## Method 1: nnU-Net (Sec. 2.1.1, 3.1)

- Split: 7 test images, 131 train, 33 validation. The challenge uses 143/20/7 instead: the same test size, but we don't know if it's the same 7 images.
- Fixed parameters: U-Net template; SGD; poly LR schedule `lr = 0.01 · (1 − e/e_max)^0.9`; 1000 epochs × 250 batches; Dice + CE loss; nnU-Net default augmentation (rotation, scaling, Gaussian noise/blur, brightness, contrast, low-res simulation, gamma, mirroring).
- Variants tested: 5-fold CV, a fixed validation set, extra augmentation (up to 520 training images), TopK + Dice loss, CE loss alone.
- Auto-configured: patch 512 × 512, batch 8 or 12, **7 downsampling steps**, 32 → 480 feature maps.
- **No postprocessing**, on purpose: it could delete small martensite islands and damage sites.
- Inference on large panoramas: sliding window, half-patch overlap, Gaussian weighting.
- Hardware: one Tesla V100, 16 GB.

### Results (Fig. 10: chosen variant = fixed validation set, Dice + CE, on the test set)

| Class | Accuracy | Dice |
|---|---|---|
| Ferrite | 94.3% | 95.8% |
| Martensite | 94.4% | 90.3% |
| Damage | 99.9% | 62.6% |
| Mean | 96.2% | 82.9% |

The variants hardly differed on pixel metrics. The authors picked the final one by **visual judgement of material scientists** (it kept thin protrusions and the connections between islands). This is a point to make in our report: pixel metrics miss what experts care about.

## Method 2: DB-GAN ensemble (Sec. 2.1.2, 3.2)

- pix2pix GAN on 250 × 250 crops (4 per image → 684), batch 10, lr 2e-4, 150 epochs.
- Postprocessing: Yen threshold + DBSCAN to find black void clusters; only voids found by both the GAN and DBSCAN are kept; then morphological cleaning and closing.
- Crops have to be stitched back together, which adds errors at the seams (Fig. 7).

### Confusion matrices (diagonals, rows = predicted)

| | Ferrite | Martensite | Damage |
|---|---|---|---|
| pix2pix GAN alone | 0.91 | 0.79 | 0.80 |
| DB-GAN ensemble | 0.99 | 0.88 | 0.90 |
| nnU-Net (250 × 250 test crops, Fig. 12) | 0.93 | 0.875 | 0.89 |
| DB-GAN (same crops, Fig. 12) | 0.97 | 0.88 | 0.89 |

The largest off-diagonal entry is **martensite ↔ ferrite (0.12–0.2)**. This is the error that biases the martensite area fraction.

## What this means for us

- **A ready-made B0:** a plain U-Net with Dice + CE. nnU-Net itself needs ~1000 epochs on a V100, which is too slow for free Colab. So use a small U-Net with a pretrained encoder and report how it compares with the paper's numbers.
- **What the agent should try first, motivated by the physics:** martensite recall on small islands (keep the resolution, multi-scale features, class-weighted or boundary-aware loss), and the martensite area-fraction error.
- **Robustness tests the judges will like:** label coarseness (thin islands are unlabelled), banding (fraction varies per field), and etch contrast varying between images.
