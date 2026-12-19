# MolGenesis HR-AFM Simulator

In-memory HR-AFM synthetic dataset generator using RDKit (MMFF94) + PPAFM (`tip='dz2'` CO quadrupole + qPlus `Fz2df`).

## Setup
    conda activate molgenesis
    pip install -e . --no-build-isolation --no-deps

## CLI Usage
Run the 4-molecule benchmark (`TOAT-Cl-2Br`, `TOAT`, `H2Pc`, `PTCDA`) with preview PNGs:
    molgenesis-sim --input data/known_molecules.csv --output data/benchmark --workers 4 --preview 4

Scale up with randomized orientations/tilts per SMILES:
    molgenesis-sim --input data/molecules.csv --output data/train_set --preset default --variants 5 --workers 4

Presets: `default` (18x18 A), `large` (22x22 A), `fast` (coarser grid), and `ai_3d` (22x22 A, flattened/tilted adsorption with depth-weighted atomic disks). `ai_3d` emits `(10, 128, 128)` stacks; its internal force scan includes one extra Z step to account for the valid-convolution window in `Fz2df`.

## Python API
    from molgenesis.simulation import SimulationConfig, simulate_molecule
    res = simulate_molecule("TOAT", "N(c1c(O2)cccc1O3)(c1c2cccc1O4)c1c3cccc14", SimulationConfig.from_preset("default"))

## Output Schema
- `df_exp.npy`: `(N_z, H, W)` float32, calibrated frequency shift (Hz) with tilt, PSF, and sensor noise (`z=0` closest).
- `df_clean.npy`: `(N_z, H, W)` float32, noise-free physical stack.
- `atomic_disks.npy`: `(H, W)` float32 `[0, 1]`, aligned ASD-AFM Gaussian atomic disks.
- `metadata.json`: SMILES, 3D adsorbed coordinates, elements, and MMFF94 charges.
- `manifest.csv`: Dataset index table for PyTorch loading.

## PyTorch Dataset

`HRAMFDataset` reads the manifest and splits by `mol_id`, keeping all variants of a molecule in one split:

```python
from molgenesis.dataset import HRAMFDataset

train = HRAMFDataset("data/train_ai3d", split="train")
validation = HRAMFDataset("data/train_ai3d", split="val", augment=False)
```

By default, model inputs use noisy `df_exp.npy`; set `use_clean=True` to use `df_clean.npy`.
