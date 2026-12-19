# MolGenesis | CO HR-AFM pilot

This small synthetic set is for testing an input pipeline and inspecting molecular contrast. It contains **20 stacks of 16 layers** from 18 unique molecules. Use `df_clean.npy` as the model input. The PNGs scale each panel separately for visual inspection.

[Download the dataset and SHA-256 checksum](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-pilot-v1)

![Twenty HR-AFM simulations with molecular names and closest support heights](../figures/afm_pilot.png)

## Load a stack

Run this Python example from the extracted directory containing `manifest.csv`.

```python
import csv
import json
from pathlib import Path
import numpy as np

with Path("manifest.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
sample = Path(rows[0]["sample_id"])
meta = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
x = np.load(sample / "df_clean.npy", allow_pickle=False)
assert x.shape == (16, 128, 128) and x.dtype == np.float32
assert np.isfinite(x).all()
print(meta["smiles"], meta["formula"], x.min(), x.max(), "Hz")
print(meta["scan"]["z_closest_A"])
```

Every value is raw simulated frequency shift Δf in Hz. There is no normalization, clipping, added noise, blur or resampling. For a batch, stack the arrays along a new first axis. Group related views by `mol_id` when splitting data. For unseen-core evaluation, hold out whole cores.

## Coordinate system

- `x[k, row, column]` is ordered by increasing height, +y and +x. Use `imshow(x[k], origin="lower", cmap="gray")` for the same orientation as the previews. All layers share a single molecular pose.
- Pixel centers are at x = −10.16 + 0.16 × column and y = −10.16 + 0.16 × row in Å. The first and last centers span 20.32 Å per axis. The full pixel footprint is 20.48 Å.
- At layer k, the closest tip support height is 6.8 + 0.1 × k Å. The center is 0.6 Å higher and the far turning point is 1.2 Å higher. The oscillation amplitude is 60 pm from equilibrium. PPAFM uses the 120 pm peak-to-peak travel. The 28 force planes span 6.8 to 9.5 Å and produce 16 Δf layers after valid convolution.
- The unrelaxed O probe is 4 Å below the support. Its relaxed position depends on the local forces. The JSON lists the support heights, nominal closest O heights and closest support heights above the highest nucleus.
- Coordinates share the XYZ frame. The core centroid sets x = y = 0. The vertical offset satisfies max(zᵢ + Rᵢ) = R-carbon, using the Lennard-Jones radii in `scan.reference_radii_A`. For a flat hydrocarbon, the carbon plane is z = 0. A protruding H can have positive z. There is no substrate plane.

## Molecular labels

Each directory has `structure.xyz` in Å, `structure.sdf` with bonds and bond orders, and `metadata.json` with explicit hydrogens, partial charges, formula, canonical SMILES, seed, pose, scan and software versions. Atom order is identical across the three files. Indices are **zero-based** in that order. Load the SDF with `removeHs=False`. Canonical SMILES may traverse atoms in a different order.

`attachment_index` identifies the core atom bonded to the first atom in `group_indices`. H marks an unsubstituted reference site. Brackets in the overview give the core atom index, independent of IUPAC numbering. The naphthalene series at index 1 includes H, OH, NH₂, CH₃, CH₂CH₃, COOH, OCH₃ and CHO. OH at indices 1 and 2 gives 2-naphthol and 1-naphthol respectively. The 2-naphthol series includes a second O–H rotamer and a separate 8° tilt. Pyrene includes H, OH and COOH. The other cores are unsubstituted controls.

## Scope of the simulation

RDKit ETKDGv3 and MMFF94 generate an isolated molecular geometry. Core alignment and rigid rotations preserve out-of-plane relief. PPAFM combines Lennard-Jones interactions and MMFF94 atomic point charges with a flexible CO tip represented by an O probe and a dz2 multipole. The charge parameter scales the multipole. The model omits explicit substrate atoms, screening and adsorption relaxation. Contrast from a protruding group can dominate the aromatic core.

The archive is standalone. In the source repository, run `python scripts/generate_afm_pilot.py --output data/pilot_repeat` from the repository root in the molgenesis environment to regenerate into a new directory. The raw pilot is separate from the existing noisy AI3D training format.
