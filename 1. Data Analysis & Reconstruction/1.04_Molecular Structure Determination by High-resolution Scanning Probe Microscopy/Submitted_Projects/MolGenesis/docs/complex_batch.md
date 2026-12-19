# MolGenesis | Complex HR-AFM batch 001

100 distinct molecular graphs, 25 scaffolds with four members each, 16 heights per graph. Start with `overview.png`. The ten sheets in `gallery/` cover all 100 samples in manifest order.

## Chemical scope

The designs use the motifs in the supplied Murchison Figures 9, 10 and C2 as qualitative references. The proposed edge groups in those figures are ambiguous. These synthetic analogues have explicit labels and do not identify the unknown experimental molecules.

| Series | Count | Examples |
| --- | ---: | --- |
| Benchmark families | 12 | TOAT, H2Pc and PTCDA families |
| Fused polycycles | 28 | Coronene, chrysene, indenofluorene, fluoranthene |
| Heterocyclic systems | 16 | Diazapyrene, perylene diimide, quinacridone |
| Partially saturated | 16 | Mixed aromatic and saturated five- or six-membered rings |
| Linked aromatic systems | 20 | Three-arm, biaryl and ethylene-bridged structures |
| Aliphatic controls | 8 | C12 and C14 backbones with acid, hydroxyl and imidazole variants |

`manifest.csv` lists all samples. Batch 001 includes the four exact matches to the repository's known SMILES (TOAT, TOAT-Cl-2Br, H2Pc and PTCDA) with a nonempty `reference` field. Later batches use new substituent combinations. To hold out the benchmark scaffold families, use `reference_series.csv` (12) and `other_series.csv` (88). Group any further splits by `core` across batches. Check previous training sets for overlap separately.

## Loading a sample

Run from the directory containing the manifest.

```python
import csv
import json
from pathlib import Path
import numpy as np

with Path("manifest.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
p = Path(rows[0]["sample_id"])
raw = np.load(p / "df_clean.npy", allow_pickle=False)
augmented = np.load(p / "df_exp.npy", allow_pickle=False)
target = np.load(p / "atomic_disks.npy", allow_pickle=False)
meta = json.loads((p / "metadata.json").read_text())
assert raw.shape == augmented.shape == (16, 128, 128)
assert raw.dtype == augmented.dtype == target.dtype == np.float32
assert target.shape == (128, 128)
print(meta["smiles"], meta["attachments"], meta["scan"]["z_closest_A"])
```

- `df_clean.npy` contains raw simulated Δf in Hz. `df_exp.npy` adds a Gaussian point spread, row flicker and detector noise with the sample seed. Noise is illustrative and has not been calibrated against experimental data. `HRAMFDataset` normalizes on load. Use NumPy directly to preserve Hz.
- `atomic_disks.npy` is a normalized synthetic target of projected heavy atoms. The gallery compares the same slice before and after added noise, the atom target and the known bond projection. These are ground truth labels, independent of model performance. White bars are 5 Å. Each row uses the same display limits for both AFM panels, selected from that clean layer. The PNGs are for inspection only.
- The projection omits H and bond multiplicity. Colors identify C (navy), N (blue), O (red), Cl (green), Br (brown). Orange dots denote ring centers for rings of size at most six. All RDKit ring memberships and geometric centers are in JSON, including the 16-membered central cycle of H2Pc in addition to its eight small rings.
- Atom indices are zero-based in the common XYZ, SDF and JSON order. Keep explicit H when reading the SDF. Bond orders are in the SDF. `attachments` lists each varied substituent, the scaffold atom and the attached atom indices. H marks an unsubstituted position. For terminal methyl sites, the H list includes all hydrogens on that carbon. Fixed groups are part of `core_smiles`.

## Physical conventions

Arrays use [height, row, column] with increasing +z, +y, +x. Use `origin="lower"` for display. Pixel centers run from −11.43 to +11.43 Å in steps of 0.18 Å on each axis (22.86 Å span). This differs from the pilot's 0.16 Å spacing. Each stack has one rigid orientation. Coordinates use the same frame as the XYZ and SDF.

The closest support heights are 6.8 through 8.3 Å at 0.1 Å steps. The reference satisfies max(zᵢ + Rᵢ) = R-carbon with PPAFM radii listed in each JSON. The nominal oxygen is 4 Å below the support before relaxation. Amplitude is 60 pm from equilibrium, equivalent to 1.2 Å peak-to-peak travel. The 28 force planes extend through 9.5 Å. PPAFM combines Lennard-Jones forces, MMFF94 charges, a flexible CO model with a dz2 multipole and Fz2df. The JSON includes scan parameters, force constants and software versions.

ETKDGv3 and MMFF94 generate the coordinates. Linked systems select the converged candidate with the smallest core thickness among up to five embeddings. Chains start with extended backbone torsions. For the linked series and the chains, an additional MMFF minimization includes a harmonic plane restraint of 6 kcal/mol/Å² on scaffold heavy atoms (all heavy atoms for chains). Hydrogens are free. The matrix and translation map the optimized pose into the scan frame. This heuristic does not model explicit Cu(111), adsorption energies, electronic screening or experimental contamination. Protruding groups can dominate the signal.

## Reproduction

In the repository root with the molgenesis Conda environment active, run these PowerShell commands. Generation resumes completed sample folders under the same plan. Use a fresh directory after changing the physics or molecular preparation.

```powershell
$batch = 1
python scripts/generate_complex_batch.py --batch $batch --workers 2
python scripts/package_complex_batch.py --batch $batch
```

The first output path is `data/MolGenesis_complex_001`. Batch 002 uses a matched design of 100 scans across 68 graphs. Repeating the same batch number reproduces the design list. The generator raises an error if a scaffold runs out of unique candidates.
