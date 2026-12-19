# Verified source notes — 2026-12-14

Follow-up: see [research/search-findings.md](research/search-findings.md) for the resolved card links, official challenge README, reference sampling-code audit and expanded split search. Real-data results are in [results/real_diagnostic_sweep/report.md](results/real_diagnostic_sweep/report.md), explicitly provisional and without a held-out split. The notes below record the initial checkpoint.

Official card: https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989

Read successfully through Miro board search for `1.25` (browser accessibility output). Challenge authors: Jie Fan and Hairong Qi, UTK. The card requires direct atomic defect inference from sparse STEM observations, versus reconstruction then detection using identical observed pixels. Inputs are public EMSeek WSe2 images/annotations, predefined sampling masks, and development/evaluation splits grouped by original image or experimental sequence. Outputs include precision, recall, localization error and processing time versus sampling fraction, and a reproducible notebook showing successes and failures.

The card does not specify mask downloads, mask geometry, fractions, seeds, localization tolerance, or a split manifest in its text. Link destinations embedded in the canvas were not extracted. No official mask or split file was found in the inspected EMSeek root or WSe2 directory listings. This does not establish that none exist elsewhere.

Dataset: https://huggingface.co/datasets/gary23ai/EMSeek
Pinned revision: `8f4a987c78af743098459e5d467f2c1b5f5c11b3`.
WSe2 has 107 images, 107 RGB masks, 107 YOLO box files. File 1 is 1024 by 1024 grayscale uint8, with 167 class-0 boxes and a mask containing black, blue, green. Palette semantics and box/mask consistency have not been independently verified. The card says RGB categories; do not silently merge them. Original parent/sequence IDs are absent from inspected metadata and remain null in the manifest. No real-data split or tiling is performed.

Correct FSHNet reference: https://github.com/icthrm/Sparse-Sampling-Reconstruction — He et al., ICCV 2021, Frequency-Spatial Hybrid Network. README lists Linux, Python 3.6, PyTorch 1.7, OpenCV 4.4 and NumPy 1.19, with pretrained models and test data. It describes frequency preprocessing followed by reconstruction; it is not the unrelated CVPR 2025 LiDAR FSHNet. Only README was downloaded; source, weights, license scope, and execution are not verified. No FSHNet result is claimed.

TEM workflow inspiration: https://github.com/SakibulIslamSazzad/emparticles_sazzad — reviewed README only. Adopt the ordering of group assignment before tiling and reproducible report generation. No source, weights, data, or planted mask-fed branch is reused. Permissions/provenance for reuse remain unresolved.

Deadline/deliverables passed from the originating session: Dec 17, 11:59 p.m. EST; open code/data/results, approximately two-minute video, 1–2 page summary. Agenda not independently verified in this session. Nothing published or submitted.
