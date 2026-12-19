# Sources and provenance

This repository contains original project code, an executed notebook, figures and written reports for Challenge 1.25. Figures show crops of EMSeek WSe2 frames under CC BY 4.0 with attribution; raw data are fetched by `pipeline/s00_fetch_data.py`, not redistributed.

- Challenge: [KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy), Challenge 1.25, Reconstruction-Free Defect Detection from Sparse STEM Measurements.
- Dataset: [gary23ai/EMSeek](https://huggingface.co/datasets/gary23ai/EMSeek), revision `8f4a987c78af743098459e5d467f2c1b5f5c11b3`, `atomic_defects/WSe2`. Original images and labels are fetched by script rather than redistributed here.
- Author archive: [EMSeek Dataset, Zenodo](https://doi.org/10.5281/zenodo.18340509). The archive metadata describes background plus two defect-related RGB classes, without chemical subtype names. It lists CC BY 4.0; the Hugging Face card states Apache 2.0. Preserve source-specific notices and attribution when obtaining data. Derived diagnostic plots cite these sources.
- Paper: Guangyao Chen, Wenhao Yuan and Fengqi You, *Bridging electron microscopy and materials analysis with an autonomous agentic platform*, Science Advances 12, eaed0583 (2026), [DOI](https://doi.org/10.1126/sciadv.aed0583).
- Sampling reference: Bintao He et al., *A Hybrid Frequency-Spatial Domain Model for Sparse Image Reconstruction in Scanning Transmission Electron Microscopy*, ICCV 2021; [official implementation](https://github.com/icthrm/Sparse-Sampling-Reconstruction). Only the 8x8 fixed-count mask geometry is independently implemented. No reference source or weights are imported into this project. The masks here are seeded project masks, not verified official challenge masks.
- Workflow inspiration only: [SakibulIslamSazzad/emparticles_sazzad](https://github.com/SakibulIslamSazzad/emparticles_sazzad). No course-project source, weights, data, or planted mask-fed branch is reused.

Publication package excludes virtual environments, credentials, raw dataset files, third-party reference source archives, full copied papers, temporary browser responses and intermediate measurement caches. Fetch scripts and pinned metadata support reproduction. The code uses NumPy, SciPy, Matplotlib, Pillow, Jupyter tooling and document/media dependencies listed in `requirements-lock.txt`.

Report text uses Times New Roman, 12 pt. Font files are not redistributed; configure `TNR_FONT_DIR` when regenerating reports on a system without the Windows fonts. GitHub controls Markdown rendering; PDF and styled HTML are the formatted reports.
