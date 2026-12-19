# Matched HR-AFM comparisons | Batch 002

The batch contains 100 scans of 68 unique molecules. There are 25 scans for each of pentacene, pyrene, perylene and tetracene. The four series share the following design.

| Scans per core | Comparison |
| ---: | --- |
| 14 | OH, NH₂, CH₃, ethyl (CH₂CH₃), COOH, OCH₃ and CHO at each of two symmetry-inequivalent carbon sites |
| 3 | OH + COOH, NH₂ + CHO, CH₃ + OCH₃ at separated sites |
| 2 | Additional OH and OCH₃ rotamers initialized at 180° and relaxed with MMFF94, paired with the 0° starts |
| 2 | The first ethyl isomer tilted by −6° and +6° around the aligned y axis, paired with the 0° pose |
| 2 | COOH with lateral stiffness 0.25 or 0.50 N/m at 60 pm |
| 2 | The same COOH geometry at 50 or 70 pm with lateral stiffness 0.34 N/m |

The first COOH isomer at 0.34 N/m and 60 pm is the shared control for the four tip comparisons. Only one tip parameter varies at a time. Radial stiffness stays at 20 N/m. The probe is a flexible O particle with a dz2 multipole representing CO. Amplitude is the displacement from equilibrium. The peak-to-peak travel passed to Fz2df is 1.0, 1.2 or 1.4 Å. The closest support heights stay at 6.8–8.3 Å in steps of 0.1 Å. Changing amplitude shifts the oscillation center.

## Working with the data

Use `sample_id` for the folder and `mol_id` for grouping related observations in training and evaluation. Split by `core` to test scaffold transfer. Always keep all variants of a molecule together. Attachment positions are zero-based atom indices in the explicit-H SDF and XYZ order. The JSON records the final geometry, rotations, partial charges, ring indices and centers. The design CSV uses `|` to separate attachment indices for molecules with two groups.

`df_clean.npy` contains raw Δf in Hz. `df_exp.npy` adds illustrative synthetic noise and blur. `atomic_disks.npy` contains normalized heavy-atom targets. For controlled comparisons use the clean stacks. Read per-sample settings from `metadata.json` under `scan`. The top-level `config.json` records defaults. Geometry uses an isolated molecule without explicit substrate atoms.

```python
import json
from pathlib import Path
import numpy as np

sample = Path("pentacene_COOH_i0_A50")
meta = json.loads((sample / "metadata.json").read_text())
raw = np.load(sample / "df_clean.npy", allow_pickle=False)
assert raw.dtype == np.float32 and list(raw.shape) == meta["scan"]["shape"]
print(meta["mol_id"], meta["scan"]["klat_N_m"], meta["scan"]["oscillation_amplitude_pm"])
```

All planned geometries fit at 128 × 128 pixels and 0.18 Å per pixel, spanning 22.86 Å between outer pixel centers. Axes are [height, row, column] with increasing +z, +y, +x. Larger geometries expand the scan to a multiple of 16 pixels, keeping the same pixel spacing and at least 1.33 Å of margin. Group different image sizes into separate minibatches or pad them before collation.

The force-field grid spans z from 1 to 7 Å at 0.1 Å spacing. The simulation checks that the relaxed probe stays inside this grid. This reduces the field computation while retaining the same support heights and frequency-shift convolution.

## Reproduction

From the repository root with the molgenesis environment active, the first command checks optimized geometries without running AFM simulations. The other commands generate and package the scans.

```powershell
python scripts/generate_complex_batch.py --batch 2 --plan-only configs/MolGenesis_complex_002_plan.csv
python scripts/generate_complex_batch.py --batch 2 --workers 2
python scripts/package_complex_batch.py --batch 2
```
