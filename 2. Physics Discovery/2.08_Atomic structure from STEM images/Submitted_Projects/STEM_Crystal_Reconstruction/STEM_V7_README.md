# STEM Crystal Reconstruction V7

**MicroHackathon 3 — Challenge 2.8**

Reconstruct a 2D crystal from a simulated 256 × 256 STEM image and its supplied chemical formula. Predictions contain lattice parameters, atomic species and fractional coordinates.

## Setup and run

1. Open `STEM_Crystal_Reconstruction_V7(3).ipynb` in Google Colab, or in VS Code/Jupyter with **Python 3.10+**.
2. Install dependencies in the notebook kernel if needed.

   ```python
   %pip install numpy scipy pandas pillow scikit-learn joblib threadpoolctl pyarrow fsspec huggingface_hub
   ```

3. Review `SCORE_TEST` in the settings cell.
4. Restart the kernel if requested, then run every cell from top to bottom.
5. Download the output files from `results_v7`.

The default loader downloads [the C2DB STEM dataset](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem) from Hugging Face. Internet access is required. The notebook runs on a CPU.

## Method

- Filter weak-periodicity training images and create an image-hash-grouped validation split.
- Measure image repeats, Fourier features and averaged atomic-column line profiles.
- Predict crystal family and lattice dimensions using image features and chemistry.
- Assign atoms using structural templates and refine projected positions.
- Estimate atomic heights and learn residual corrections from four-fold training predictions.
- Refit on all retained training examples and export 352 test structures.

Training answers provide known structures and pixel-scale calibration. Test prediction uses images and question formulas. The imaging direction is fixed to (001).

## Data and settings

The dataset contains **3,155 training** and **352 test** rows. The saved configuration removes 13 training images, leaving **3,142**, with **2,514 fitting / 628 validation** rows.

| Setting | Default |
| --- | --- |
| `SPLIT_SEED` | `28` |
| `MIN_REPEAT_SCORE` | `0.10` |
| `REFINE_STRUCTURE` | `True` |
| `SCORE_TEST` | `True` |
| `OUTPUT_DIR` | `Path("results_v7")` |

Set **`SCORE_TEST = False`** to run validation and generate test predictions without reading test answers. When enabled, test answers are loaded after prediction export for local scoring.

## Outputs

All outputs are written to `results_v7/`.

| File | Contents |
| --- | --- |
| `STEM_2_8_V7.csv.zip` | Submission CSV with `id` and `prediction` columns |
| `performance_summary.csv`, `metrics.json` | Aggregate evaluation results |
| `validation_per_structure.csv` | Individual validation errors |
| `test_per_structure.csv` | Individual test errors when scoring is enabled |
| `validation_split.csv`, `excluded_training_images.csv` | Data split and filtering records |

Predictions are complete POSCAR structures with literal `\n` line separators. The archive is reopened to verify IDs, compositions, lattice vectors and coordinates. Confirm the required submission naming and encoding with the challenge instructions.

## Evaluation

Targets are **lattice-a MAE below 0.30 Å** and **structure RMSD below 0.10 Å**. Lattice MAE includes all images. Mean RMSD covers successful matches, with failures and match coverage reported separately.

Validation informed model settings, and the public test split was evaluated during development. Reported scores describe development performance using the local scorer.

For reproducible handover, include this notebook, a tested environment file with pinned package versions, run instructions and the prediction archive.
