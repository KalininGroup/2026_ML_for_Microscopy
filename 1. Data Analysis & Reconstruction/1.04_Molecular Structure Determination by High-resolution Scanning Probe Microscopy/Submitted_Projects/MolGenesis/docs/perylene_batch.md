# Perylene side groups | Batch 003

100 HR-AFM scans of 68 unique molecules. All use the same perylene core. Every substitution is attached at a specific carbon in the original scaffold. The scaffold geometry can relax as the groups change. The new graphs are distinct from the perylene derivatives in batch 002.

## Design

- Seven single substitutions at index 3 complement the positional isomers at indices 2 and 1 in batch 002.
- The 49 double substitutions form a complete 7 × 7 matrix. At index 2 and independently at index 11 the possible groups are OH, NH₂, CH₃, ethyl (CH₂CH₃), COOH, OCH₃ and CHO. Hold one position fixed to isolate changes at the other. The sites are inequivalent, so swapping unlike groups produces a different molecular graph.
- Twelve triple substitutions at indices 2, 11 and 16 combine polar groups and bulky side chains.
- Eight additional rotamers change the initial OH or OCH₃ torsion from 0° to 180° before MMFF94 relaxation. The final dihedral is in the pose metadata.
- Eight additional scans tilt four ethyl derivatives by −6° and +6° around the aligned y axis.
- Sixteen tip controls use four aldehyde derivatives. For each, the reference is 0.34 N/m lateral stiffness at 60 pm. Other scans change lateral stiffness to 0.25 or 0.50 N/m at 60 pm, or amplitude to 50 or 70 pm at 0.34 N/m. The XYZ coordinates remain fixed.

Indices start at zero in the explicit-H SDF and XYZ order. The suffix i2 denotes atom index 2 in this ordering. Canonical SMILES can traverse atoms in a different order. The arrays share the XYZ frame, with the scaffold centroid at the lateral origin.

## Data

```python
from pathlib import Path
import json
import numpy as np

sample = Path("perylene_OH_i2_CHO_i11_base")
meta = json.loads((sample / "metadata.json").read_text())
raw = np.load(sample / "df_clean.npy", allow_pickle=False)
assert raw.shape == (16, 128, 128) and raw.dtype == np.float32
print(meta["mol_id"], meta["attachments"], meta["scan"]["z_closest_A"])
```

Use `mol_id` for grouped splits so variants of one molecule stay together. For a strict scaffold holdout, exclude perylene and its derivatives from other training batches as well. This series tests sensitivity to edge groups within one scaffold. Avoid claiming generalization to unseen cores based on these comparisons alone.

`df_clean.npy` contains raw Δf in Hz. `df_exp.npy` adds illustrative synthetic noise and blur. `atomic_disks.npy` contains projected heavy-atom labels. The gallery compares the same slice before and after added noise, the atom target and the known bond projection. Orange dots mark small-ring centers and white bars span 5 Å. Each row has its own display range.

Read the effective simulation parameters from `metadata.json` under `scan`. Arrays use [height, row, column] with increasing +z, +y, +x. XY pixel centers span 22.86 Å at 0.18 Å spacing. The closest tip support heights range from 6.8 to 8.3 Å in steps of 0.1 Å. The reference satisfies max(zᵢ + Rᵢ) = R-carbon. The nominal oxygen is 4 Å below the support. The oscillation amplitude is measured from equilibrium. The peak-to-peak travel passed to Fz2df is twice this value.

The PPAFM force grid spans z from 1 to 7 Å at 0.1 Å spacing. The simulation verifies that the relaxed probe stays inside the grid. The model uses a flexible CO probe, MMFF94 point charges and a dz2 multipole. There are no explicit substrate atoms or substrate screening.

## Reproduction

From the repository root in the molgenesis Conda environment, run the following PowerShell commands.

```powershell
python scripts/generate_complex_batch.py --batch 3 --plan-only configs/MolGenesis_complex_003_plan.csv
python scripts/generate_complex_batch.py --batch 3 --workers 2
python scripts/package_complex_batch.py --batch 3
```
