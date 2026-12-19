# Installation and requirements

## System requirements

| Requirement | Details |
|---|---|
| Python | **3.12** is the reference interpreter; 3.10 or newer is required. |
| Memory / disk | A few GB of RAM is enough for one field; the unzipped datasets are the largest disk item. |
| Browser | Only for the optional local assistant UI (`run_pigeon_assistant.py`) and the offline replay viewer HTML. |

## Python packages

All packages are listed in the root `requirements.txt` and installed in one step.

| Package | Used for | Required? |
|---|---|---|
| `numpy`, `scipy`, `pandas` | All numerical work, tables, filtering, registration | yes |
| `matplotlib`, `pillow` | Figures, TIFF reading/writing | yes |
| `scikit-image` | AFM entropy feature map | optional: the map is skipped with a warning |
| `opencv-python-headless` | ECC registration refinement (diagnostic) | optional: the step is skipped with a warning |
| `scikit-learn`, `tifffile` | EDS processing: GMM segmentation, spatial ML, EDS TIFFs | for the brass EDS workflow |
| `pytest` | Test suite | for development |

## Install

```bash
git clone https://github.com/tipiorgup/Pigeon_project
cd Pigeon_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Check the installation without any microscope data:

```bash
python examples/synthetic_demo.py
python -m pytest -q -m "not data"
```

The scripts in `src/` are run directly (`python src/run_afm.py ...`); there is no package install step. The tests
find `afmflow` through `pythonpath = src` in `pytest.ini`.

## Data

The FusionScope datasets are **not** in the repository. Download the
[Hackathon 3 – Quantum Design Challenge](https://www.dropbox.com/scl/fo/6orwbrak4x9rzu7ra9oow/AO_6vu6x-vV7Pq35u73GOyw?rlkey=rp8pf744c1x9i0fmv44z8eymk&st=3j72kxb2&e=2&dl=0)
packages, unzip them into one folder and point Pigeon at it:

```bash
export PIGEON_DATA="/absolute/path/to/unpacked-packages"
export EDS_ROOT="$PIGEON_DATA/FusionScope_Hackathon_Brass_Dataset_20261202"   # brass EDS workflow only
python src/run_afm.py --check
```

| Package | Needed for |
|---|---|
| `FusionScope_Hackathon_Brass_Dataset_20261202` | brass field, EDS workflow, request planner, benchmark, replay |
| `FusionScope_Hackathon_Polymer_Dataset_20261202` | `polymer_fine`, `polymer_broad` |
| `FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths` | `wire_afm`, `wire_700um_survey` |

Any unzip layout works: `io.resolve_base` finds the sample folders (for example `.../data/Brass`) under the root
automatically, and reports an error if a folder is missing or ambiguous. `EDS_ROOT` must directly contain `data/Brass`.

```{important}
Keep generated results, raw data, and local paths out of public commits. `results/` is ignored by
Git, but files that are already tracked are not protected by ignore rules.
```
