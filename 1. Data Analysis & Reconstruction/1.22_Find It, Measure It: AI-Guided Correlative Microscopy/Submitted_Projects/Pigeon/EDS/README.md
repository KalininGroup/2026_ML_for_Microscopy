# EDS Analysis and Intelligent Measurement Planning

Team Pigeon — Machine Learning for Microscopy Hackathon 3

Author: Harijyoti Mandal

## Objective

Extract chemical information from EDS spectra, correlate
it with SEM/BSD measurements, and recommend targeted
EDS and AFM measurements using machine learning.

## Notebook workflow

| Notebook | Purpose |
|---|---|
| 01 | Dataset exploration and validation |
| 02 | EDS peak extraction and GMM segmentation |
| 03 | Multimodal registration |
| 03B | Landmark-based registration correction |
| 04 | Correlative machine learning |
| 05 | Intelligent measurement planning |

## Installation

pip install -r requirements.txt

## Execution

Run the notebooks in numerical order.

Set ROOT in each notebook to the original FusionScope
brass dataset directory containing the data folder.

Intermediate results are generated in the results folder.

The original experimental dataset is not included.

## Scientific status

- EDS spectral analysis and segmentation completed.
- EDS-SEM registration remains provisional.
- Spatial cross-validation implemented.
- Measurement planning demonstrated retrospectively.
- Independent registration and AFM validation pending.

EDS signal ratios are not calibrated concentrations.
GMM labels are not independently verified chemical phases.

## Team integration

- Harijyoti: EDS, chemical ML and measurement planning.
- Claudia: AFM and surface geometry validation.
- Ganga: SEM/BSD and surface reconstruction.

