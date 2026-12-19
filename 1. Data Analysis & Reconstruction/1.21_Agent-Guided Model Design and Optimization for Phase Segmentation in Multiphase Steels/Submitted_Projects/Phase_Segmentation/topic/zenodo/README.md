# Source: Zenodo record 11224127

https://zenodo.org/records/11224127 · dataset DOI 10.5281/zenodo.11224127

| Field | Value |
|---|---|
| Title | Automated Segmentation of Large Image Datasets using Artificial Intelligence for Microstructure Characterisation and Damage Analysis |
| Creators | Setareh Medghalchi (contact); researchers Joscha Kortmann, Sang-Hyeok Lee, Ehsan Karimi; supervisors Ulrich Kerzel, Sandra Korte-Kerzel. RWTH Aachen University (community: RWTH Materials) |
| Published | May 20, 2024, v1 |
| License | CC BY 4.0: we may use and redistribute it, with attribution |
| Associated paper | https://doi.org/10.1016/j.matdes.2024.113031 (see [../paper/](../paper/)) |
| Files | One archive, `Microstructure_Segmetation.zip` (spelled this way), **3.7 GB**, md5 `e57cbacd4398826ff991ff84e34ac429` |
| Keywords | High-Resolution Electron Microscopy, microstructure image segmentation, deep learning, dual-phase steels, GAN, nnU-Net |

## What this means for us

- This is the **original** archive. The challenge uses a **prepared 170-pair subset** that "is distributed separately" (proposal, section 04). We still need to get that subset: see [../contact/](../contact/).
- The record page does not list image size, format or SEM settings. The paper does: 512 × 512 px, 32 px/µm, three classes (ferrite, martensite, damage). See [../paper/](../paper/).
- If we can't get the prepared subset, our fallback is to download the 3.7 GB zip into Colab (not into the repo) and build the split ourselves. Then our numbers won't be comparable with other teams' numbers.
